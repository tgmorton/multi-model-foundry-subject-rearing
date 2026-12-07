"""Percent-level extension of the frozen selection-v5 arms above 90% (2026-12-07).

Study 2 removes subject pronouns in cumulative decile slices (10, 20, ..., 90, 100 percent). This adds the
levels 91, 92, ..., 99 for the three removal orders used in the study, without touching any existing table:

  rand        the shared random order
  robbi       most recoverable first (bidirectional roberta-large, +-250)
  robbianti   least recoverable first (the reversed robbi label)

Every new level is nested: level 90+s removes everything level 90 removes in that arm, plus the first s of ten
equal sub-bins of the arm's LAST decile (the one level 90 keeps), so 91 is inside 92 is inside ... inside 100.

  rand       the v5 random deciles are floor(perm * 10 / N) of one seeded permutation (seed 42 train, 43 pool).
             The same permutation is regenerated here and checked against every stored rand_decile; the
             percent bin is floor(perm * 100 / N), i.e. the SAME random order read at a finer grain.
  robbi      inside robbi decile 9, ascending roberta surprisal (rank_value).
  robbianti  inside robbianti decile 9 (= robbi decile 0, the saturated most-recoverable tenth), descending
             roberta surprisal (ascending the label's own negated rank_value).
  ties       broken by one seeded random key per corpus (--tie-seed), recorded in the manifest. Robbi's last
             decile has almost no ties; robbianti's is saturated and has many (counted in the manifest).
  pool       pull_10M follows the v5 convention: train-derived absolute thresholds (searchsorted, side=left)
             for the ranked arms, its own permutation for rand.

Output: two labels in the selection-v5 layout, read by the UNCHANGED graded ablation
(preprocessing/ablations/remove_subject_pronouns_graded.py), which removes `<arm>_decile < K/10`:

  <out>/selection_v5/robbi_p90/{train_90M,pull_10M}/<genre>.parquet      + SELECTION_MANIFEST.json
  <out>/selection_v5/robbianti_p90/{train_90M,pull_10M}/<genre>.parquet  + SELECTION_MANIFEST.json

In these tables the decile columns are RECODED so the existing K = 10..90 select the new percent levels:

    percent level P (91..99)  <->  K = (P - 90) * 10        info_decile / rand_decile = max(0, first_level - 91)

where first_level is the lowest level (10, 20, ..., 90, 91, ..., 99, 100) at which the instance is removed. The
true first level is kept beside it in `info_first_level` / `rand_first_level`, with the source deciles in
`src_info_decile` / `src_rand_decile`. K = 100 still removes everything. V5_FAMILY.json is not modified.

    python analysis/recoverability/emit_selection_pct90.py --sel <dir holding selection_v5/> [--out <dir>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

GENRES = ["bnc_spoken", "childes", "gutenberg", "open_subtitles", "simple_wiki", "switchboard"]
LEVELS = list(range(10, 100, 10)) + list(range(91, 100)) + [100]
RAND_SEED = {"train_90M": 42, "pull_10M": 43}


def load(sel: Path, label: str, corpus: str) -> pd.DataFrame:
    frames = []
    for g in GENRES:                                   # the order the v5 emitter concatenated them in
        d = pq.read_table(sel / label / corpus / f"{g}.parquet").to_pandas()
        d["genre"] = g
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def rand_percent(df: pd.DataFrame, corpus: str) -> np.ndarray:
    """floor(perm * 100 / N) of the v5 permutation, after checking it reproduces every stored decile."""
    n = len(df)
    perm = np.random.RandomState(RAND_SEED[corpus]).permutation(n).astype(np.int64)
    dec = (perm * 10 // max(n, 1)).astype(np.int8)
    if not np.array_equal(dec, df.rand_decile.to_numpy()):
        raise SystemExit(f"{corpus}: the seeded permutation does not reproduce rand_decile "
                         f"({int((dec != df.rand_decile.to_numpy()).sum()):,} rows differ); row order changed?")
    return (perm * 100 // n).astype(np.int16)


def first_level(decile: np.ndarray, sub: np.ndarray) -> np.ndarray:
    """Lowest removal level: (d + 1) * 10 below the last decile; 91 + sub inside it, 100 for the last sub-bin."""
    out = (decile.astype(np.int16) + 1) * 10
    last = decile == 9
    out[last] = np.where(sub[last] < 9, 91 + sub[last], 100)
    return out


def ordered_subbins(value: np.ndarray, tie: np.ndarray):
    """Ten equal sub-bins by ascending (value, tie). Returns sub-bin per row, the upper value threshold of
    sub-bins 0..8, and tie statistics."""
    order = np.lexsort((tie, value))
    n = len(value)
    sub = np.empty(n, dtype=np.int8)
    sub[order] = (np.arange(n, dtype=np.int64) * 10 // n).astype(np.int8)
    thr = [float(value[sub <= s].max()) for s in range(9)]
    vals, counts = np.unique(value, return_counts=True)
    straddle = [int(((value == t) & (sub > s)).sum()) for s, t in enumerate(thr)]
    stats = {"n": int(n), "distinct_values": int(len(vals)), "rows_sharing_a_value": int(counts[counts > 1].sum()),
             "largest_tie_group": int(counts.max()),
             "rows_equal_to_a_threshold_but_in_a_later_bin": straddle}
    return sub, thr, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sel", type=Path, required=True, help="directory that holds selection_v5/")
    ap.add_argument("--out", type=Path, default=None, help="where to write selection_v5/<new labels> (default: --sel)")
    ap.add_argument("--tie-seed", type=int, default=20261207)
    a = ap.parse_args()
    src = a.sel / "selection_v5"
    dst = (a.out or a.sel) / "selection_v5"
    report = {}
    for label, new in (("robbi", "robbi_p90"), ("robbianti", "robbianti_p90")):
        man_src = json.loads((src / label / "SELECTION_MANIFEST.json").read_text())
        assert man_src["selection_version"] == 5
        info = {}
        thr = None
        for corpus in ("train_90M", "pull_10M"):
            df = load(src, label, corpus)
            rp = rand_percent(df, corpus)
            assert np.array_equal(rp // 10, df.rand_decile.to_numpy())
            rand_sub = (rp % 10).astype(np.int8)
            last = (df.info_decile == 9).to_numpy()
            value = df.rank_value.to_numpy()[last]          # ascending = this label's removal order
            sub = np.zeros(len(df), dtype=np.int8)
            if corpus == "train_90M":
                tie = np.random.RandomState(a.tie_seed).permutation(int(last.sum()))
                sub[last], thr, ties = ordered_subbins(value, tie)
            else:
                sub[last] = np.searchsorted(np.array(thr), value, side="left").astype(np.int8)
                ties = None
            df["src_info_decile"] = df.info_decile.astype(np.int8)
            df["src_rand_decile"] = df.rand_decile.astype(np.int8)
            df["info_first_level"] = first_level(df.src_info_decile.to_numpy(), sub)
            df["rand_first_level"] = first_level(df.src_rand_decile.to_numpy(), rand_sub)
            df["info_decile"] = np.clip(df.info_first_level - 91, 0, 9).astype(np.int8)
            df["rand_decile"] = np.clip(df.rand_first_level - 91, 0, 9).astype(np.int8)
            # the unchanged consumer rule on the recoded columns must give exactly the nested level sets
            for p in range(91, 100):
                k = (p - 90) * 10
                assert ((df.info_decile < k // 10) == (df.info_first_level <= p)).all()
                assert ((df.rand_decile < k // 10) == (df.rand_first_level <= p)).all()
            assert ((df.info_first_level <= 90) == (df.src_info_decile < 9)).all()
            assert ((df.rand_first_level <= 90) == (df.src_rand_decile < 9)).all()
            cdir = dst / new / corpus
            cdir.mkdir(parents=True, exist_ok=True)
            for g, gdf in df.groupby("genre", sort=False):
                pq.write_table(pa.Table.from_pandas(
                    gdf[["line_idx", "token_i", "form", "rank_value", "info_decile", "rand_decile", "info_first_level",
                         "rand_first_level", "src_info_decile", "src_rand_decile"]], preserve_index=False),
                    cdir / f"{g}.parquet")
            n = len(df)
            info[corpus] = {
                "n": int(n),
                "removed_at_level": {"info": {str(p): int((df.info_first_level <= p).sum()) for p in LEVELS},
                                     "rand": {str(p): int((df.rand_first_level <= p).sum()) for p in LEVELS}},
                "share_removed_at_level": {"info": {str(p): float((df.info_first_level <= p).mean()) for p in LEVELS},
                                           "rand": {str(p): float((df.rand_first_level <= p).mean()) for p in LEVELS}},
                "last_decile_ties": ties,
            }
            print(f"{new} {corpus}: n={n:,}; info removed at 90/91/95/99: "
                  + ", ".join(f"{info[corpus]['removed_at_level']['info'][str(p)]:,}" for p in (90, 91, 95, 99)))
        man = {
            "selection_version": 5,
            "ranking_label": new,
            "derived_from": label,
            "ranking": man_src["ranking"],
            "purpose": "percent levels 91..99 for the info arm of '%s' and for the shared rand arm" % label,
            "k_semantics": "tables are RECODED: the graded ablation's K = (P - 90) * 10 removes percent level P "
                           "(K=10 -> 91%, ..., K=90 -> 99%, K=100 -> all); do not use these tables for levels <= 90",
            "k_to_percent": {str((p - 90) * 10): p for p in range(91, 100)},
            "first_level_columns": "info_first_level / rand_first_level hold the lowest level (10..90 by tens, "
                                   "91..99, 100) at which an instance is removed",
            "nesting": "level 90+s = everything level 90 removes in the arm + the first s of ten equal sub-bins of "
                       "the arm's last decile",
            "info_order_in_last_decile": "ascending rank_value of this label (robbi: most recoverable first; "
                                         "robbianti: least recoverable first), ties by a seeded random key",
            "tie_seed": a.tie_seed,
            "last_decile_subbin_upper_thresholds": thr,
            "rand_order": "floor(perm * 100 / N) of the v5 permutation (RandomState seed %d train / %d pool), "
                          "verified against every stored rand_decile" % (RAND_SEED["train_90M"], RAND_SEED["pull_10M"]),
            "population_n": info["train_90M"]["n"],
            "genres": GENRES,
            "train_90M": info["train_90M"],
            "pool": {"corpus": "pull_10M", "info": "train-derived absolute sub-bin thresholds (searchsorted, side=left)",
                     **info["pull_10M"]},
        }
        (dst / new).mkdir(parents=True, exist_ok=True)
        (dst / new / "SELECTION_MANIFEST.json").write_text(json.dumps(man, indent=2))
        report[new] = man
    print("labels emitted:", ", ".join(report), "->", dst)


if __name__ == "__main__":
    main()
