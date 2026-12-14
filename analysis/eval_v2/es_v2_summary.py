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

    n_runs = head[head.model == "gpt2_large"].cell.nunique()
    series = [
        ("ngram_3", "3-gram", "#2a78d6", "o"),
        ("ngram_5", "5-gram", "#0d366b", "o"),
        ("gpt2_large_pooled", f"GPT-2 large, mean of {n_runs} runs", "#eb6834", "s"),
    ]
    rows = [
        ("Antecedent, adverbial clause\nobject reading − subject reading", HEADLINES[0][0]),
        ("Antecedent, complement clause\nobject reading − subject reading", HEADLINES[1][0]),
        ("Verb form, 1sg\nimperfect − preterite", HEADLINES[2][0]),
        ("Verb form, 3sg\nimperfect − preterite", HEADLINES[3][0]),
        ("Real text, 1sg\nwritten with pronoun − written without", HEADLINES[4][0]),
        ("Real text, 2sg\nwritten with pronoun − written without", HEADLINES[5][0]),
        ("Real text, 1pl\nwritten with pronoun − written without", HEADLINES[6][0]),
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
        offs = np.linspace(0.24, -0.24, len(cells))
        for (r, color, marker), off in zip(cells, offs):
            ax.plot([r.lo, r.hi], [y0 + off, y0 + off], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.plot(r.margin_diff, y0 + off, ls="none", marker=marker, markersize=7.5, color=color,
                    markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        runs = d[(d.contrast == contrast) & (d.model == "gpt2_large")].margin_diff.values
        ax.plot(runs, np.full(len(runs), y0 + offs[-1] - 0.16), ls="none", marker="|", markersize=7,
                markeredgewidth=1.4, color="#eb6834", alpha=0.75, zorder=2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _ in rows][::-1], color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.3, 0.6)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6])
    ax.set_xticklabels(["−0.2", "0", "+0.2", "+0.4", "+0.6"])
    ax.set_xlabel("Difference in pronoun margin between the two cells")
    header(
        fig,
        "Difference in pronoun margin between matched cells: Spanish-trained GPT-2 large and n-grams (version 2 items)",
        "Margin = score with the pronoun minus score without it, frequency-corrected, per token. Bars: 95% interval "
        "over items.\nEnd of training. Ticks under the orange bar: individual runs. Cased format and real-text sets. Items unvetted.",
    )
    handles = [plt.Line2D([], [], color=c, lw=2, marker=m, markersize=7, markeredgecolor=SURFACE, label=lab)
               for _, lab, c, m in series]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.86 / 6.4), ncol=3, frameon=False,
               handlelength=2.2, columnspacing=1.6, fontsize=10, labelcolor=INK)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"v2_headline_measures.{ext}", dpi=200)
    plt.close(fig)


def fig_formats(by_cond: pd.DataFrame, out_dir: Path) -> None:
    """Preference per constructed cell in the two renderings, GPT-2 large, mean over runs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.eval_v2.es_staging_summary import AXIS, INK, INK2, SURFACE, header

    d = by_cond[(by_cond.model == "gpt2_large") & (by_cond.measure == "mean")
                & by_cond.set.isin(["constructed", "constructed_cased"])]
    n_runs = d.cell.nunique()
    t = d.groupby(["category", "condition", "set"]).pref.mean().unstack("set").reset_index()
    order = ["subject_drop", "subject_drop_ambiguous", "antecedent", "embedded_drop", "conjunction", "control",
             "expletive", "object_drop", "extraction", "postverbal_subject", "se_impersonal", "clitic_climbing"]
    t["rank"] = t.category.map({c: i for i, c in enumerate(order)})
    t = t.sort_values(["rank", "condition"]).reset_index(drop=True)
    styles = {"constructed": ("Lowercase, punctuation split off", "#2a78d6", "o"),
              "constructed_cased": ("Capitals and attached punctuation (as in training text)", "#eb6834", "s")}
    fig, ax = plt.subplots(figsize=(10.5, 10.2))
    fig.subplots_adjust(left=0.36, right=0.97, bottom=0.065, top=1 - 1.25 / 10.2)
    ax.grid(axis="x")
    ax.axvline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    n = len(t)
    for i, r in t.iterrows():
        y = n - 1 - i
        if i and r.category != t.category[i - 1]:
            ax.axhline(y + 0.5, color=AXIS, lw=0.8, zorder=1)
        ax.plot([r.constructed, r.constructed_cased], [y, y], color=AXIS, lw=2, zorder=2, solid_capstyle="round")
        for key, (_, color, marker) in styles.items():
            ax.plot(r[key], y, ls="none", marker=marker, markersize=8, color=color, markeredgecolor=SURFACE,
                    markeredgewidth=1.3, zorder=3, clip_on=False)
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{r.category} / {r.condition}" for _, r in t.iterrows()][::-1], color=INK, fontsize=9.5)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Preference for the version containing the word (share of pairs)")
    header(
        fig,
        "Preference for the version containing the word, by cell, in two text formats: Spanish-trained GPT-2 large",
        f"Version 2 constructed items (744 pairs). Usual score. End of training, mean of {n_runs} runs. Items unvetted.",
    )
    handles = [plt.Line2D([], [], ls="none", marker=m, markersize=8, color=c, markeredgecolor=SURFACE, label=lab)
               for lab, c, m in styles.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.70 / 10.2), ncol=2, frameon=False,
               columnspacing=1.6, fontsize=10, labelcolor=INK, handletextpad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"v2_preference_by_cell_two_formats.{ext}", dpi=200)
    plt.close(fig)


def over_training(results: Path, out_dir: Path) -> None:
    """The difference measures at every checkpoint, when the `_traj_provisional` benchmarks have been scored."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.eval_v2.es_staging_summary import AXIS, INK, INK2, SURFACE, header

    rows = []
    for name in ("constructed_cased", "natural"):
        tdir = results / f"null_subj_es_v2_{name}_traj_provisional"
        cells = sorted((tdir / "items").glob("cell_id=gpt2_large-es-baseline-h1-s*.parquet")) if tdir.exists() else []
        if not cells:
            continue
        uni = load_cell(results / bench(name) / "items" / "cell_id=ngram_1-es-baseline-h0-s0.parquet")
        uni = uni[uni.checkpoint_step == uni.checkpoint_step.max()].set_index(KEY)
        for path in cells:
            c = load_cell(path)
            u = uni.reindex(pd.MultiIndex.from_frame(c[KEY]))
            assert (u.n_one.values == c.n_one.values).all() and (u.n_zero.values == c.n_zero.values).all(), path
            c["m_slor"] = (c.lp_one - u.uni_one.values) / c.n_one - (c.lp_zero - u.uni_zero.values) / c.n_zero
            ck = pd.read_parquet(tdir / "checkpoints" / path.name, columns=["checkpoint_step", "tokens_seen"])
            c = c.merge(ck.drop_duplicates("checkpoint_step"), on="checkpoint_step")
            cond = c.groupby(["checkpoint_step", "tokens_seen", "condition"]).m_slor.mean().unstack("condition")
            for label, which, a, b, _ in HEADLINES:
                if (which == "CONSTRUCTED") != (name == "constructed_cased"):
                    continue
                d = (cond[a[0]] - cond[b[0]]).reset_index(name="diff")
                d["contrast"], d["cell"] = label, path.stem.replace("cell_id=", "")
                rows.append(d)
    if not rows:
        return
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(out_dir / "v2_over_training.csv", index=False)
    n_runs = t.cell.nunique()

    panels = [
        ("Antecedent: object reading − subject reading", [(HEADLINES[0][0], "Adverbial clause"), (HEADLINES[1][0], "Complement clause")]),
        ("Verb form: imperfect − preterite", [(HEADLINES[2][0], "1sg"), (HEADLINES[3][0], "3sg")]),
        ("Real text: written with pronoun − written without", [(HEADLINES[4][0], "1sg"), (HEADLINES[5][0], "2sg"), (HEADLINES[6][0], "1pl")]),
    ]
    colors = ["#2a78d6", "#eb6834", "#1baf7a"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.9), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.21, top=1 - 0.95 / 4.9, wspace=0.07)
    for ax, (title, lines) in zip(axes, panels):
        ax.grid(axis="y")
        ax.axhline(0, color=INK2, lw=0.9, zorder=1)
        handles = []
        for (label, short), color in zip(lines, colors):
            g = t[(t.contrast == label) & (t.tokens_seen >= 1e6)].groupby("tokens_seen")["diff"]
            mean, lo, hi = g.mean(), g.min(), g.max()
            if not len(mean):
                continue
            ax.fill_between(mean.index, lo.values, hi.values, color=color, alpha=0.15, lw=0, zorder=1.5)
            ax.plot(mean.index, mean.values, color=color, lw=2, zorder=3, solid_capstyle="round")
            handles.append(plt.Line2D([], [], color=color, lw=2, label=short))
        ax.set_xscale("log")
        ax.set_xlim(1e6, 4.5e9)
        ax.set_xticks([1e6, 1e7, 1e8, 1e9])
        ax.set_xticklabels(["1M", "10M", "100M", "1B"])
        ax.minorticks_off()
        ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("Training tokens seen")
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=10,
                  labelcolor=INK, handlelength=2.0, columnspacing=1.4)
    axes[0].set_ylabel("Difference in pronoun margin")
    header(
        fig,
        "Difference in pronoun margin between matched cells over training: Spanish-trained GPT-2 large (version 2 items)",
        f"Frequency-corrected score, per token. Line: mean of {n_runs} runs. Band: range across runs. Items unvetted.",
    )
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"v2_over_training.{ext}", dpi=200)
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
    fig_formats(by_cond, args.out_dir)

    rows = []
    for label, which, a, b, is_paired in HEADLINES:
        for s in (["constructed", "constructed_cased"] if which == "CONSTRUCTED" else [which]):
            for cell, g in allm[allm.set == s].groupby("cell"):
                for col in ("m_mean", "m_slor"):
                    f = paired if is_paired else unpaired
                    m, lo, hi, pa, pb, n = f(g, a, b, col)
                    rows.append(dict(contrast=label, set=s, cell=cell, model=cell.split("-")[0], measure=col[2:],
                                     margin_diff=m, lo=lo, hi=hi, pref_a=pa, pref_b=pb, n=n))
    neural = allm[allm.model == "gpt2_large"]
    n_runs = neural.cell.nunique()
    pooled = (neural.groupby(["set"] + KEY)[["m_mean", "m_slor"]].mean().reset_index())
    for label, which, a, b, is_paired in HEADLINES:
        for s in (["constructed", "constructed_cased"] if which == "CONSTRUCTED" else [which]):
            g = pooled[pooled.set == s]
            for col in ("m_mean", "m_slor"):
                f = paired if is_paired else unpaired
                m, lo, hi, pa, pb, n = f(g, a, b, col)
                rows.append(dict(contrast=label, set=s, cell=f"gpt2_large-mean-of-{n_runs}-runs", model="gpt2_large_pooled",
                                 measure=col[2:], margin_diff=m, lo=lo, hi=hi, pref_a=pa, pref_b=pb, n=n))
    head = pd.DataFrame(rows)
    head.to_csv(args.out_dir / "v2_headline.csv", index=False)
    fig_headline(head, args.out_dir)
    over_training(args.results, args.out_dir)

    core = by_cond[by_cond.set.isin(["constructed", "constructed_cased"])]
    fmt = core.pivot_table(index=["model", "cell", "measure", "category", "condition"], columns="set", values="pref").reset_index()
    fmt.to_csv(args.out_dir / "v2_formats.csv", index=False)

    pd.set_option("display.width", 250)
    show = head[(head.set != "constructed")].copy()
    show["who"] = np.where(show.model == "gpt2_large", "gpt2_large " + show.cell.str.split("-s").str[-1].str[:4], show.model)
    show = show[show.model != "ngram_4"]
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
