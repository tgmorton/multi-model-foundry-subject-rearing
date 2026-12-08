"""Per-decile overt-subject preference for n-gram and neural cells on one test set.

Reads the eval_v2 `items` parquets of a benchmark, keeps the last checkpoint of
each cell, and scores each minimal pair two ways:

  mean  overt wins if its mean log-probability per token is higher
  slor  overt wins if (sum log p - sum unigram log p) / n_tokens is higher

Neural cells carry no unigram sums, so their SLOR uses the unigram cell
(`ngram_1`) trained on the same corpus. Cells whose token counts differ from the
unigram cell (BERT, which has its own tokenizer) get no SLOR.

Output: one row per (arch, arm, level, seed, measure, decile) with the share of
pairs won by the overt form and the pair count, plus an item-level table used
for bootstrap intervals.

    python -m analysis.ngram.ngram_vs_neural_table \
        --items data/eval_results/null_subj_test10m_rater_base_s18500_v1/items \
        --item-key evaluation/stimuli/null-subj-test10m-rater-base-s18500-v1/item_key.csv \
        --rejected review/drawn_rejected_cand.txt \
        --out-dir analysis/eval_v2/figures/ngram_baselines
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

CELL_RE = re.compile(
    r"^cell_id=(?P<arch>[a-z0-9_]+)-en-"
    r"(?P<corpus>pdrop2_(?P<arm>robbianti|robbi|rand|all)(?P<k>\d+)_base|baseline)"
    r"-h0-s(?P<seed>\d+)$"
)
COLS = [
    "item_id",
    "pronoun_status",
    "checkpoint_step",
    "target_sum_log_prob",
    "target_n_tokens",
    "target_unigram_sum_log_prob",
]


def load_cell(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=COLS)
    df = df[df.checkpoint_step == df.checkpoint_step.max()]
    wide = df.pivot(index="item_id", columns="pronoun_status")
    out = pd.DataFrame(index=wide.index)
    for status, tag in ((1, "overt"), (0, "null")):
        out[f"lp_{tag}"] = wide[("target_sum_log_prob", status)].astype(float)
        out[f"n_{tag}"] = wide[("target_n_tokens", status)].astype(float)
        out[f"uni_{tag}"] = pd.to_numeric(
            wide[("target_unigram_sum_log_prob", status)], errors="coerce"
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument("--item-key", required=True, type=Path)
    ap.add_argument("--rejected", type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()

    key = pd.read_csv(args.item_key)
    key = key[key.in_natural]
    if args.rejected:
        rej = {int(x) for x in args.rejected.read_text().split()}
        key = key[~((key.pool == "natural") & key.cand_id.isin(rej))]
    decile = key.set_index("item_id").decile

    cells = {}
    for path in sorted(args.items.glob("cell_id=*.parquet")):
        m = CELL_RE.match(path.stem)
        if not m:
            continue
        arm = m["arm"] or "none"
        level = int(m["k"]) if m["k"] else 0
        cells[(m["arch"], m["corpus"], arm, level, int(m["seed"]))] = path

    unigram = {
        corpus: load_cell(path)
        for (arch, corpus, *_), path in cells.items()
        if arch == "ngram_1"
    }

    item_rows = []
    skipped_slor: set[str] = set()
    for (arch, corpus, arm, level, seed), path in cells.items():
        c = load_cell(path)
        if c.uni_overt.isna().all():
            u = unigram[corpus].reindex(c.index)
            if (u.n_overt == c.n_overt).all() and (u.n_null == c.n_null).all():
                c["uni_overt"], c["uni_null"] = u.uni_overt, u.uni_null
            else:
                # Different tokenizer (BERT): no matching unigram table, no SLOR.
                skipped_slor.add(arch)
        c = c[c.index.isin(decile.index)]
        mean_win = (c.lp_overt / c.n_overt) > (c.lp_null / c.n_null)
        slor_win = (
            ((c.lp_overt - c.uni_overt) / c.n_overt)
            > ((c.lp_null - c.uni_null) / c.n_null)
        ).where(c.uni_overt.notna())
        item_rows.append(
            pd.DataFrame(
                {
                    "arch": arch,
                    "arm": arm,
                    "level": level,
                    "seed": seed,
                    "item_id": c.index,
                    "decile": decile.reindex(c.index).values,
                    "mean": mean_win.values,
                    "slor": slor_win.values,
                }
            )
        )
    items = pd.concat(item_rows, ignore_index=True)

    if skipped_slor:
        print("no SLOR (token counts differ from the unigram cells):", sorted(skipped_slor))
    long = items.melt(
        id_vars=["arch", "arm", "level", "seed", "item_id", "decile"],
        value_vars=["mean", "slor"],
        var_name="measure",
        value_name="win",
    )
    long = long.dropna(subset=["win"])
    long["win"] = long.win.astype(float)
    by_decile = (
        long.groupby(["arch", "arm", "level", "seed", "measure", "decile"])
        .win.agg(pref="mean", n="size")
        .reset_index()
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    by_decile.to_csv(args.out_dir / "pref_by_decile.csv", index=False)
    items.to_parquet(args.out_dir / "pair_wins.parquet", index=False)
    print(f"{len(cells)} cells, {decile.size} pairs per cell -> {args.out_dir}")


if __name__ == "__main__":
    main()
