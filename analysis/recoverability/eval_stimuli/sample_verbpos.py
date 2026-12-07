#!/usr/bin/env python3
"""Draw a verb x position balanced set of main-clause subject-pronoun items from the test-set candidates.

The decile sets (sample_sets.py) balance recoverability; they cannot say whether a model's preference for
the overt subject depends on the verb that follows the subject or on where the subject stands, because
few verbs have enough items. This draw balances exactly those two things and keeps recoverability as a
covariate.

  verb       the word right after the subject pronoun in the sentence as written (lowercase; "can't" is
             a different word from "can"). Only verbs and auxiliaries. Candidates never have a contracted
             pronoun ("I'm", "he's" are filtered out upstream), so auxiliaries appear in their full form.
  position3  line_initial      the pronoun is the first word of its corpus line (utterance-initial)
             sentence_initial  it starts a sentence inside a line
             after_marker      only discourse material stands before it ("No, I ...", "And then he ...")

Every verb x position3 cell gets --per-cell items. Inside a cell the draw spreads over source group
(conversation / subtitles / written) and then person as evenly as the candidates allow: the next item
always comes from the source group with the fewest items so far, and within it from the person with the
fewest. Sentences that open with a dash or a quote mark are left out (a dash opens a new speaker turn in
subtitles, so "sentence-initial" would not mean what it says), and so are restarts where the context ends
in the very pronoun the sentence opens with. Items that an earlier review accepted are taken first, then
a fixed pseudo-random order, so a redraw keeps every item that is still eligible. Two drawn items are never
within --min-gap-lines of each other in a corpus file. Thin cells are drawn first. With --keep-drawn, every
item of an earlier draw that is still eligible stays where it was and only the gaps left by rejected items
are filled.

The same surface checks and limits as sample_sets.py apply (clean(), main-clause positions, target length,
rater tokens). Deleting the pronoun must give exactly the null version. Two more labels are kept as
covariates and not balanced: negated (the verb is followed by not / never) and question (the sentence ends
in a question mark). Items whose null version starts
with a bare verb form (want, need, think, know, love, like, have) are kept and flagged null_bare_verb:
those forms are the verbs themselves. Bare action verbs (go, do, see, get, ...) are not in the verb list,
because their null versions read as imperatives.

Each verb carries its CHILDES drop share: among main-set dropped subjects (verb form rules out or makes
unlikely an imperative) and spoken pronoun subjects of the same speakers, the share dropped before that
word. childes_drop_share is set only when the word has at least --childes-min dropped and spoken sites;
childes_drop_share_raw and the two counts are always given.

Outputs in --out-dir (the layout build_stimuli_root.py reads):
  sets.parquet, sets.meta.json, items_flat.csv
  verb_position_counts.csv     drawn and available items per verb x position3
  shortfall.csv                cells that could not be filled
  childes_verb_drop_share.csv  the per-word CHILDES counts

    python analysis/recoverability/eval_stimuli/sample_verbpos.py --dir <test_10M dir> \\
        --childes-sites data/recoverability/analysis/natural_drop/sites_scored.parquet \\
        --out-dir <test_10M dir>/sets/verbpos_v1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sample_sets as S  # noqa: E402

WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
CLITIC = {"'m": "am", "'s": "is", "'re": "are", "'ll": "will", "'ve": "have", "'d": "would"}
# 44 verbs spanning the CHILDES drop-share range (share in brackets where the word has enough sites)
VERBS = [
    # rarely dropped before
    "will", "am", "like", "know", "would", "could", "are", "can", "have", "should",
    # middle
    "were", "is", "wanted", "was", "saw", "looked", "did", "wants", "think", "said",
    # often dropped before
    "had", "want", "does", "says", "thought", "called", "forgot", "has", "heard", "went", "gave", "need", "love", "took",
    # most often dropped before
    "found", "told", "made", "came", "got", "fell", "goes", "looks", "sounds", "makes",
]
POSITIONS = ["line_initial", "sentence_initial", "after_marker"]
PERSON_CELL = {"1sg": "subj_1sg", "1pl": "subj_1pl", "2": "subj_2", "3sg": "subj_3sg", "3pl": "subj_3pl"}


def childes_shares(path: Path, min_sites: int) -> pd.DataFrame:
    """Per word after the subject slot: dropped and spoken site counts in CHILDES and the share dropped."""
    s = pd.read_parquet(path, columns=["kind", "verb_class", "line_text", "after", "form"])
    s = s[(s.kind == "overt") | s.verb_class.isin(["inflected", "stative"])]

    def nxt(kind, line_text, after, form):
        if kind == "null":
            a = WORD.findall(after.lower()) if isinstance(after, str) else []
            return a[0] if a else "?"
        w = WORD.findall(re.sub(r"^\*[A-Z0-9]+:\t", "", line_text).lower())
        for i, x in enumerate(w):
            if x == form:
                return w[i + 1] if i + 1 < len(w) else "?"
            if "'" in x and x.split("'")[0] == form:
                return CLITIC.get("'" + x.split("'")[1], "?")
        return "?"

    s["word"] = [nxt(*r) for r in zip(s.kind, s.line_text, s.after, s.form)]
    c = (s[s.word != "?"].groupby(["word", "kind"]).size().unstack(fill_value=0)
         .rename(columns={"null": "childes_n_dropped", "overt": "childes_n_spoken"}))
    c["childes_drop_share_raw"] = c.childes_n_dropped / (c.childes_n_dropped + c.childes_n_spoken)
    ok = (c.childes_n_dropped >= min_sites) & (c.childes_n_spoken >= min_sites)
    c["childes_drop_share"] = c.childes_drop_share_raw.where(ok)
    return c.reset_index()


def verb_after(overt: str, null: str, form: str):
    """The word after the pronoun, whether deleting exactly the pronoun gives the null version, and whether
    the verb is followed by not / never."""
    a, b = overt.split(), null.split()
    i = next((j for j in range(len(a)) if j >= len(b) or a[j].lower() != b[j].lower()), None)
    if i is None or i + 1 >= len(a):
        return "?", False, False
    exact = a[i].lower() == form and [x.lower() for x in a[:i] + a[i + 1:]] == [x.lower() for x in b]
    w = WORD.findall(a[i + 1].lower())
    after = WORD.findall(a[i + 2].lower()) if i + 2 < len(a) else []
    negated = bool(after) and after[0] in ("not", "never")
    return (w[0] if w and a[i + 1].lower().startswith(w[0]) else "?"), exact, negated


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True, help="directory with candidates and score tables")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--childes-sites", type=Path, required=True, help="sites_scored.parquet of the natural-drop analysis")
    ap.add_argument("--childes-min", type=int, default=25)
    ap.add_argument("--label", default="robbi", help="rater whose item and corpus scores are the main covariate")
    ap.add_argument("--extra-rater", nargs="*", default=[], metavar="LABEL",
                    help="more raters to attach as covariates (items_<LABEL>__*.parquet; deciles from "
                         "<LABEL>_manifest.json when it exists)")
    ap.add_argument("--verbs", nargs="*", default=VERBS)
    ap.add_argument("--per-cell", type=int, default=12)
    ap.add_argument("--max-item-tokens", type=int, default=110)
    ap.add_argument("--target-words", type=int, nargs=2, default=[4, 20])
    ap.add_argument("--min-gap-lines", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--reviewed", type=Path, default=None, help="reviewed.csv of earlier reads (accepted items go first)")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="files of cand_ids rejected on review")
    ap.add_argument("--keep-drawn", type=Path, default=None,
                    help="sets.parquet of an earlier draw: every item of it that is still eligible stays in its cell, "
                         "and only the gaps are filled (a redraw after review then changes nothing else)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    c = pd.read_parquet(a.dir / "items_candidates.parquet")
    cols = {"surp": "surp_item", "decile": "decile_item", "n_tokens": "rater_tokens"}
    item = pd.concat([pd.read_parquet(p) for p in sorted(a.dir.glob(f"items_{a.label}__*.parquet"))]).rename(columns=cols)
    d = c.merge(item[["cand_id", "surp_item", "decile_item", "rater_tokens", "top1"]], on="cand_id", how="left")
    corp = pd.read_parquet(a.dir / f"{a.label}__all.parquet")[["stem", "line_idx", "char_start", "surp", "decile"]]
    d = d.merge(corp.rename(columns={"surp": "surp_corpus", "decile": "decile_corpus"}), on=["stem", "line_idx", "char_start"], how="left")
    extra_cols = []
    for lab in a.extra_rater:
        e = pd.concat([pd.read_parquet(p) for p in sorted(a.dir.glob(f"items_{lab}__*.parquet"))])[["cand_id", "surp"]]
        e = e.rename(columns={"surp": f"surp_{lab}"})
        mf = a.dir / f"{lab}_manifest.json"
        if mf.exists():
            thr = np.array(json.loads(mf.read_text())["decile_upper_thresholds"])
            e[f"decile_{lab}"] = np.where(e[f"surp_{lab}"].notna(), np.searchsorted(thr, e[f"surp_{lab}"].fillna(0), side="left"), -1)
            extra_cols.append(f"decile_{lab}")
        extra_cols.append(f"surp_{lab}")
        d = d.merge(e, on="cand_id", how="left")
    d["parent_cand_id"], d["variant"] = d.cand_id, False
    d["genre_group"] = d.stem.map(S.GENRE_GROUP)
    d["position"] = [S.position(n, t, p) for n, t, p in zip(d.lead_n, d.lead_text, d.lead_pos)]
    d["place"] = np.where(d.line_initial, "line-initial", np.where(d.sent_initial, "sentence-initial", "internal"))
    d["null_bare_verb"] = (d.ptype == "matrix") & (d.r1_pos == "VERB") & (d.r1 == d.r1_lemma)
    n0 = len(d)
    d = d[(d.decile_item >= 0) & d.decile_corpus.notna()]
    d = d[S.clean(d)]
    d = d[(d.ptype == "matrix") & d.position.isin(["initial", "after_marker"]) & d.r1_pos.isin(["VERB", "AUX"])
          & d.target_words.between(*a.target_words) & (d.rater_tokens <= a.max_item_tokens)].copy()
    va = [verb_after(o, n, f) for o, n, f in zip(d.target_overt, d.target_null, d.form)]
    d["verb"], d["exact_diff"], d["negated"] = [x[0] for x in va], [x[1] for x in va], [x[2] for x in va]
    d["question"] = d.target_overt.str.strip().str.rstrip("\"'”’)").str.endswith("?")
    n_inexact = int((~d.exact_diff).sum())
    d = d[d.exact_diff & (d.verb != "?")]
    # a sentence that opens with a dash or a quote mark is a new speaker turn in subtitles and fiction: the
    # pronoun then counts as sentence-initial although it opens an utterance, so such sentences are left out
    lead_punct = ~d.target_overt.str.strip().str[0].str.isalpha()
    n_lead = int(lead_punct.sum())
    d = d[~lead_punct]
    # a restart across the sentence break: the context ends in the very pronoun the sentence opens with ("... that I I | I like ...")
    last = d.context.str.strip().str.split().str[-1].fillna("").str.lower().str.strip(".,;:!?\"'")
    restart = (d.position != "after_marker") & (last == d.form)
    n_restart = int(restart.sum())
    d = d[~restart]
    d["position3"] = np.where(d.line_initial, "line_initial", np.where(d.sent_initial, "sentence_initial", "after_marker"))
    assert ((d.position3 == "after_marker") == (d.position == "after_marker")).all(), "position labels disagree"
    d["utterance_initial"] = d.position3 == "line_initial"
    d["clause_initial"] = d.position3 != "after_marker"
    d["verb_pos"] = d.r1_pos
    rejected = {int(x) for f in a.exclude for x in f.read_text().split()}
    n_rej = int(d.cand_id.isin(rejected).sum())
    d = d[~d.cand_id.isin(rejected)]
    accepted = set()
    if a.reviewed and a.reviewed.exists():
        rv = pd.read_csv(a.reviewed)
        accepted = set(rv[rv.problem == "none"].cand_id)
    d["accepted"] = d.cand_id.isin(accepted)
    d["rand"] = ((d.cand_id.astype(np.uint64) * np.uint64(2654435761) + np.uint64(a.seed)) % np.uint64(2**32)) / 2**32
    d["decile"] = d.decile_item.astype(int)
    d["exact"] = d.decile_corpus == d.decile_item
    d["tier"] = np.where((d.decile_corpus - d.decile_item).abs() <= 1, 1, 2)
    d["cell"], d["category"], d["matched"] = d.person.map(PERSON_CELL), "subject_drop", True
    pool = d[d.verb.isin(a.verbs)]
    print(f"candidates {n0:,}; main-clause pool with a verb after the pronoun {len(d):,} (left out: {n_inexact:,} where "
          f"deleting the pronoun does not give the null version, {n_lead:,} whose sentence opens with a dash or quote mark, {n_restart:,} restarts across the sentence break, {n_rej:,} rejected on review); in the verb list {len(pool):,}")

    avail = pool.groupby(["verb", "position3"]).size().unstack(fill_value=0).reindex(index=a.verbs, columns=POSITIONS, fill_value=0)
    taken: dict = {}
    keep = set()
    if a.keep_drawn and a.keep_drawn.exists():
        keep = set(pd.read_parquet(a.keep_drawn, columns=["cand_id"]).cand_id)
    pool = pool.assign(kept=pool.cand_id.isin(keep))
    for r in pool[pool.kept].itertuples():             # kept items hold their lines before anything new is drawn
        taken.setdefault(r.stem, []).append(r.line_idx)

    def free(stem, line):
        return all(abs(line - t) >= a.min_gap_lines for t in taken.get(stem, ()))

    drawn, short = [], []
    cells = sorted(((v, p) for v in a.verbs for p in POSITIONS), key=lambda vp: avail.loc[vp[0], vp[1]])
    for verb, pos in cells:
        u = pool[(pool.verb == verb) & (pool.position3 == pos)].sort_values(["accepted", "rand"], ascending=[False, True])
        kept = u[u.kept].head(a.per_cell)
        queues = {k: list(g.itertuples()) for k, g in u[~u.kept].groupby(["genre_group", "person"], sort=True)}
        count = {k: 0 for k in queues}
        by_genre, by_person = kept.genre_group.value_counts().to_dict(), kept.person.value_counts().to_dict()
        for k, n in kept.groupby(["genre_group", "person"]).size().items():
            if k in count:
                count[k] = int(n)
        got = list(kept.cand_id)
        while len(got) < a.per_cell and queues:
            # the source group with the fewest items so far, then the person with the fewest
            k = min(queues, key=lambda q: (by_genre.get(q[0], 0), by_person.get(q[1], 0), count[q], q))
            r = None
            while queues[k]:
                x = queues[k].pop(0)
                if free(x.stem, x.line_idx):
                    r = x
                    break
            if r is None:
                del queues[k]
                continue
            got.append(r.cand_id)
            count[k] += 1
            by_genre[k[0]] = by_genre.get(k[0], 0) + 1
            by_person[k[1]] = by_person.get(k[1], 0) + 1
            taken.setdefault(r.stem, []).append(r.line_idx)
            if not queues[k]:
                del queues[k]
        if len(got) < a.per_cell:
            short.append({"verb": verb, "position3": pos, "wanted": a.per_cell, "found": len(got), "available": int(avail.loc[verb, pos])})
        drawn.append(u.set_index("cand_id").loc[got].reset_index())
    sets = pd.concat(drawn, ignore_index=True).sort_values(["verb", "position3", "cand_id"]).reset_index(drop=True)
    shares = childes_shares(a.childes_sites, a.childes_min)
    shares.to_csv(a.out_dir / "childes_verb_drop_share.csv", index=False)
    sets = sets.merge(shares.rename(columns={"word": "verb"}), on="verb", how="left")
    sets.insert(0, "item_id", np.arange(1, len(sets) + 1))
    assert sets.cand_id.is_unique and sets.norm_target.is_unique, "duplicate item or target"
    assert not sets.duplicated(["context", "target_overt"]).any(), "duplicate context and target"
    sets.drop(columns=["rand", "norm_target", "exact_diff", "kept"]).to_parquet(a.out_dir / "sets.parquet")
    pd.DataFrame(short, columns=["verb", "position3", "wanted", "found", "available"]).to_csv(a.out_dir / "shortfall.csv", index=False)
    counts = sets.groupby(["verb", "position3"]).size().unstack(fill_value=0).reindex(index=a.verbs, columns=POSITIONS, fill_value=0)
    table = counts.add_prefix("drawn_").join(avail.add_prefix("available_"))
    table["drawn_total"] = counts.sum(axis=1)
    table = table.join(shares.set_index("word")).reset_index().rename(columns={"index": "verb"})
    table.to_csv(a.out_dir / "verb_position_counts.csv", index=False)
    flat = ["item_id", "verb", "position3", "cell", "form", "person", "genre_group", "stem", "decile", "surp_item", "surp_corpus",
            "decile_corpus", *extra_cols, "null_bare_verb", "verb_pos", "negated", "question", "accepted", "childes_drop_share", "childes_drop_share_raw",
            "context", "target_overt", "target_null", "cand_id", "context_words", "target_words"]
    sets[flat].to_csv(a.out_dir / "items_flat.csv", index=False)
    meta = {"label": a.label, "position": "verbpos", "pool": None, "n_items": len(sets), "seed": a.seed,
            "per_cell": a.per_cell, "verbs": a.verbs, "positions": POSITIONS, "n_candidates": n0, "n_pool": int(len(pool)),
            "extra_raters": a.extra_rater, "extra_cols": extra_cols, "cells_short": len(short),
            "excluded_on_review": len(rejected), "accepted_on_review": int(sets.accepted.sum()),
            "null_bare_verb_items": int(sets.null_bare_verb.sum()), "childes_min_sites": a.childes_min,
            "max_item_tokens": a.max_item_tokens, "target_words": a.target_words, "min_gap_lines": a.min_gap_lines,
            "kept_from_earlier_draw": int(sets.kept.sum())}
    (a.out_dir / "sets.meta.json").write_text(json.dumps(meta, indent=2))
    pd.set_option("display.width", 200)
    print(f"drew {len(sets):,} items in {int((counts > 0).values.sum())} cells; {len(short)} cells short; "
          f"{int(sets.accepted.sum()):,} accepted in an earlier read; {int(sets.null_bare_verb.sum()):,} flagged null_bare_verb")
    print(table[["verb", *[f"drawn_{p}" for p in POSITIONS], "drawn_total", "childes_drop_share", "childes_drop_share_raw"]].round(2).to_string(index=False))
    print("person:", sets.person.value_counts().to_dict(), "| source:", sets.genre_group.value_counts().to_dict(),
          "| robbi decile:", sets.decile.value_counts().sort_index().tolist())
    if short:
        print("SHORTFALL"); print(pd.DataFrame(short).to_string(index=False))


if __name__ == "__main__":
    main()
