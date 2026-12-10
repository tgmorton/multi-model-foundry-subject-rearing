"""Spanish baseline models and n-grams on the version-2 Spanish sets (provisional, unvetted).

For each pair the margin is score(member with the word) minus score(member without it), under two scores:

  mean  mean log-probability per token
  slor  (sum log p - sum unigram log p) / n_tokens, with the unigram table of the same training corpus
        (neural cells borrow the sums from the unigram n-gram cell; token counts are asserted equal)

Tables written to --out-dir:
  v2_by_condition.csv   preference (share of pairs with margin > 0) and mean margin per cell, model and set
  v2_headline.csv       the three difference measures, per model, with a paired or two-sample 95% interval
  v2_formats.csv        the same constructed cells in the two renderings

    python -m analysis.eval_v2.es_v2_summary --results data/eval_results --out-dir analysis/eval_v2/figures/es_baseline
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.eval_v2.es_staging_summary import KEY, load_cell

SETS = ["constructed", "constructed_cased", "natural"]


def bench(name: str) -> str:
    return f"null_subj_es_v2_{name}_provisional"


def load_set(results: Path, name: str) -> pd.DataFrame:
    d = results / bench(name) / "items"
    uni = load_cell(d / "cell_id=ngram_1-es-baseline-h0-s0.parquet")
    uni = uni[uni.checkpoint_step == uni.checkpoint_step.max()].set_index(KEY)
    frames = []
    for path in sorted(d.glob("cell_id=*.parquet")):
        cell = path.stem.replace("cell_id=", "")
        c = load_cell(path)
        c = c[c.checkpoint_step == c.checkpoint_step.max()].copy()
        if c.uni_one.isna().all():
            u = uni.reindex(pd.MultiIndex.from_frame(c[KEY]))
            assert (u.n_one.values == c.n_one.values).all() and (u.n_zero.values == c.n_zero.values).all(), cell
            c["uni_one"], c["uni_zero"] = u.uni_one.values, u.uni_zero.values
        c["m_mean"] = c.lp_one / c.n_one - c.lp_zero / c.n_zero
        c["m_slor"] = (c.lp_one - c.uni_one) / c.n_one - (c.lp_zero - c.uni_zero) / c.n_zero
        c["cell"], c["model"], c["set"] = cell, cell.split("-")[0], name
        frames.append(c[["set", "cell", "model"] + KEY + ["m_mean", "m_slor"]])
    return pd.concat(frames, ignore_index=True)


def ci(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    return m, m - 1.96 * se, m + 1.96 * se


def paired(d: pd.DataFrame, cond_a: list[str], cond_b: list[str], col: str):
    """Mean over items of margin(a) - margin(b), items paired on item_id."""
    a = d[d.condition.isin(cond_a)].groupby("item_id")[col].mean()
    b = d[d.condition.isin(cond_b)].groupby("item_id")[col].mean()
    diff = (a - b).dropna()
    pa = (d[d.condition.isin(cond_a)][col] > 0).mean()
    pb = (d[d.condition.isin(cond_b)][col] > 0).mean()
    return (*ci(diff.values), pa, pb, len(diff))


def unpaired(d: pd.DataFrame, cond_a: list[str], cond_b: list[str], col: str):
    a = d[d.condition.isin(cond_a)][col].values
    b = d[d.condition.isin(cond_b)][col].values
    m = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return m, m - 1.96 * se, m + 1.96 * se, (a > 0).mean(), (b > 0).mean(), min(len(a), len(b))


HEADLINES = [
    # (label, set, category, conditions A, conditions B, paired?)
    ("antecedent, adverbial: object reading minus subject reading", "CONSTRUCTED", ["ant_adv_obj"], ["ant_adv_subj"], True),
    ("antecedent, complement: object reading minus subject reading", "CONSTRUCTED", ["ant_comp_obj"], ["ant_comp_subj"], True),
    ("ambiguous verb, 1sg: imperfect minus preterite", "CONSTRUCTED", ["amb_1sg_impf"], ["amb_1sg_pret"], True),
    ("ambiguous verb, 3sg: imperfect minus preterite", "CONSTRUCTED", ["amb_3sg_impf"], ["amb_3sg_pret"], True),
    ("real text, 1sg: written with pronoun minus written without", "natural", ["nat_overt_1sg"], ["nat_null_1sg"], False),
    ("real text, 2sg: written with pronoun minus written without", "natural", ["nat_overt_2sg"], ["nat_null_2sg"], False),
    ("real text, 1pl: written with pronoun minus written without", "natural", ["nat_overt_1pl"], ["nat_null_1pl"], False),
]


def fig_headline(head: pd.DataFrame, out_dir: Path) -> None:
    """Dot and 95% interval per contrast: GPT-2 large runs against the 3-gram and 5-gram."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.eval_v2.es_staging_summary import AXIS, INK, INK2, SURFACE, header

    series = [
        ("ngram_3", "3-gram", "#2a78d6", "o"),
        ("ngram_5", "5-gram", "#0d366b", "o"),
        ("gpt2_large", "GPT-2 large (one marker per run)", "#eb6834", "s"),
    ]
    rows = [
        ("Antecedent, adverbial clause\nobject reading − subject reading", HEADLINES[0][0]),
        ("Antecedent, complement clause\nobject reading − subject reading", HEADLINES[1][0]),
        ("Ambiguous verb form, 1sg\nimperfect − preterite", HEADLINES[2][0]),
        ("Ambiguous verb form, 3sg\nimperfect − preterite", HEADLINES[3][0]),
        ("Real text, 1sg\nwritten with pronoun − without", HEADLINES[4][0]),
        ("Real text, 2sg\nwritten with pronoun − without", HEADLINES[5][0]),
        ("Real text, 1pl\nwritten with pronoun − without", HEADLINES[6][0]),
    ]
    d = head[(head.measure == "slor") & (head.set != "constructed")]
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    fig.subplots_adjust(left=0.30, right=0.97, bottom=0.11, top=1 - 1.38 / 6.4)
    ax.grid(axis="x")
    ax.axvline(0, color=INK2, lw=0.9, zorder=1)
    n = len(rows)
    for i, (label, contrast) in enumerate(rows):
        y0 = n - 1 - i
        if i in (2, 4):
            ax.axhline(y0 + 0.5, color=AXIS, lw=0.8, zorder=1)
        cells = []
        for model, _, color, marker in series:
            for _, r in d[(d.contrast == contrast) & (d.model == model)].sort_values("cell").iterrows():
                cells.append((r, color, marker))
        offs = np.linspace(0.27, -0.27, len(cells))
        for (r, color, marker), off in zip(cells, offs):
            ax.plot([r.lo, r.hi], [y0 + off, y0 + off], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r.margin_diff, y0 + off, ls="none", marker=marker, markersize=7.5, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _ in rows][::-1], color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.3, 0.6)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["−0.2", "0", "+0.2", "+0.4", "+0.6"])
    ax.set_xlabel("Difference in how much the model favours the pronoun (frequency-corrected score, per token)")
    header(
        fig,
        "Spanish-trained GPT-2 large: clear on real pronoun use, suggestive on verb ambiguity, nothing on the antecedent",
        "Each row is a difference between two matched cells, so a model that just prefers shorter sentences sits "
        "at zero. Bars: 95% interval over items.\nEnd of training, two runs. Items are unvetted.",
    )
    handles = [plt.Line2D([], [], color=c, lw=2, marker=m, markersize=7, markeredgecolor=SURFACE, label=lab)
               for _, lab, c, m in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.86 / 6.4), ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.6, fontsize=10, labelcolor=INK)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"v2_headline_measures.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    allm = pd.concat([load_set(args.results, s) for s in SETS], ignore_index=True)
    print("cells:", allm.groupby("set").cell.nunique().to_dict())

    rows = []
    for (s, cell, model, cat, cond), g in allm.groupby(["set", "cell", "model", "category", "condition"]):
        for col in ("m_mean", "m_slor"):
            rows.append(dict(set=s, cell=cell, model=model, category=cat, condition=cond, measure=col[2:],
                             pref=(g[col] > 0).mean(), mean_margin=g[col].mean(), n=len(g)))
    by_cond = pd.DataFrame(rows)
    by_cond.to_csv(args.out_dir / "v2_by_condition.csv", index=False)

    rows = []
    for label, which, a, b, is_paired in HEADLINES:
        for s in (["constructed", "constructed_cased"] if which == "CONSTRUCTED" else [which]):
            for cell, g in allm[allm.set == s].groupby("cell"):
                for col in ("m_mean", "m_slor"):
                    f = paired if is_paired else unpaired
                    m, lo, hi, pa, pb, n = f(g, a, b, col)
                    rows.append(dict(contrast=label, set=s, cell=cell, model=cell.split("-")[0], measure=col[2:],
                                     margin_diff=m, lo=lo, hi=hi, pref_a=pa, pref_b=pb, n=n))
    head = pd.DataFrame(rows)
    head.to_csv(args.out_dir / "v2_headline.csv", index=False)
    fig_headline(head, args.out_dir)

    core = by_cond[by_cond.set.isin(["constructed", "constructed_cased"])]
    fmt = core.pivot_table(index=["model", "cell", "measure", "category", "condition"], columns="set", values="pref").reset_index()
    fmt.to_csv(args.out_dir / "v2_formats.csv", index=False)

    pd.set_option("display.width", 250)
    show = head[(head.set != "constructed")].copy()
    show["who"] = np.where(show.model == "gpt2_large", "gpt2_large " + show.cell.str.split("-s").str[-1].str[:4], show.model)
    for measure in ("mean", "slor"):
        t = show[show.measure == measure]
        print(f"\n== headline, {measure} (cased + natural): margin difference [95%]; pref A / pref B")
        for label in [h[0] for h in HEADLINES]:
            print(label)
            for _, r in t[t.contrast == label].iterrows():
                print(f"   {r.who:18s} {r.margin_diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]   {r.pref_a:.2f} / {r.pref_b:.2f}  n={r.n}")
    neural = by_cond[(by_cond.model == "gpt2_large")].groupby(["set", "measure", "category", "condition"]).pref.mean().unstack(["set", "measure"])
    print("\n== GPT-2 large, preference by cell (mean of runs)")
    print(neural.round(2).to_string())


if __name__ == "__main__":
    main()
