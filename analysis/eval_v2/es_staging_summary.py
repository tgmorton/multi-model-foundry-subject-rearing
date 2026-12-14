"""Spanish baseline runs on the provisional Spanish test set, next to English.

Benchmark `null_subj_v2_es_staging_provisional` holds the unvetted Spanish
staging items (696 pairs). This script scores each minimal pair two ways and
writes tables and two figures:

  mean  the member with `pronoun_status` 1 wins if its mean log-probability per token is higher
  slor  it wins if (sum log p - sum unigram log p) / n_tokens is higher

Spanish neural cells carry no unigram sums; they borrow them from the Spanish
unigram cell (`ngram_1-es-baseline`), same tokenizer, token counts asserted
equal. English cells (`null_subj_v2_condition_matched_v1`, baseline) carry
their own.

    python -m analysis.eval_v2.es_staging_summary \
        --results data/eval_results \
        --flagged ~/.cache/subject-drop/overnight/es_stimuli_audit/flagged_items.csv \
        --out-dir analysis/eval_v2/figures/es_baseline
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ES_BENCH = "null_subj_v2_es_staging_provisional"
EN_BENCH = "null_subj_v2_condition_matched_v1"
KEY = ["category", "condition", "item_id"]

SURFACE, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e9e8e3", "#c4c3bc"
LANG = {
    "en": dict(label="English-trained", color="#2a78d6", marker="o"),
    "es": dict(label="Spanish-trained", color="#eb6834", marker="s"),
}
MEASURE_NAME = {"mean": "Usual score", "slor": "Frequency-corrected score"}

# What the member scored as "1" contains, and the eight categories shared with English.
SHARED = [
    ("subject_drop", "Subject pronoun, verb marks person and number"),
    ("subject_drop_no_agreement", "Subject pronoun, verb form without agreement"),
    ("embedded_drop", "Embedded subject pronoun"),
    ("conjunction", "Subject pronoun in second conjunct"),
    ("expletive", "Expletive subject"),
    ("control", "Pronoun in a control clause"),
    ("object_drop", "Object pronoun (clitic)"),
    ("extraction", "'that' / 'que' before the gap"),
]

plt.rcParams.update(
    {
        "font.family": ["Arial", "Helvetica Neue", "DejaVu Sans"],
        "font.size": 10.5,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def load_cell(path: Path) -> pd.DataFrame:
    cols = KEY + [
        "pronoun_status", "checkpoint_step", "target_sum_log_prob", "target_n_tokens",
        "target_unigram_sum_log_prob",
    ]
    df = pd.read_parquet(path, columns=cols)
    wide = df.pivot_table(
        index=["checkpoint_step"] + KEY, columns="pronoun_status",
        values=["target_sum_log_prob", "target_n_tokens", "target_unigram_sum_log_prob"],
        aggfunc="first", dropna=False,
    )
    out = pd.DataFrame(index=wide.index)
    for status, tag in ((1, "one"), (0, "zero")):
        out[f"lp_{tag}"] = wide[("target_sum_log_prob", status)].astype(float)
        out[f"n_{tag}"] = wide[("target_n_tokens", status)].astype(float)
        out[f"uni_{tag}"] = pd.to_numeric(wide[("target_unigram_sum_log_prob", status)], errors="coerce")
    # dropna=False keeps the all-missing unigram columns of neural cells, but also builds every
    # combination of the index levels; keep only the pairs that exist.
    return out.dropna(subset=["lp_one", "lp_zero"]).reset_index()


def add_wins(c: pd.DataFrame) -> pd.DataFrame:
    c["mean"] = ((c.lp_one / c.n_one) > (c.lp_zero / c.n_zero)).astype(float)
    slor = ((c.lp_one - c.uni_one) / c.n_one) > ((c.lp_zero - c.uni_zero) / c.n_zero)
    c["slor"] = slor.astype(float).where(c.uni_one.notna() & c.uni_zero.notna())
    return c


def load_all(results: Path) -> pd.DataFrame:
    es_dir = results / ES_BENCH
    uni = load_cell(es_dir / "items" / "cell_id=ngram_1-es-baseline-h0-s0.parquet")
    uni = uni[uni.checkpoint_step == uni.checkpoint_step.max()].set_index(KEY)
    frames = []
    for lang, bench, pattern in (
        ("es", ES_BENCH, "cell_id=gpt2_large-es-baseline-h1-s*.parquet"),
        ("es", ES_BENCH, "cell_id=ngram_*-es-baseline-h0-s0.parquet"),
        ("en", EN_BENCH, "cell_id=gpt2_large-en-baseline-h0-s*.parquet"),
    ):
        for path in sorted((results / bench / "items").glob(pattern)):
            cell = path.stem.replace("cell_id=", "")
            c = load_cell(path)
            if lang == "es" and c.uni_one.isna().all():
                u = uni.reindex(pd.MultiIndex.from_frame(c[KEY]))
                assert (u.n_one.values == c.n_one.values).all() and (u.n_zero.values == c.n_zero.values).all(), cell
                c["uni_one"], c["uni_zero"] = u.uni_one.values, u.uni_zero.values
            ck = pd.read_parquet(
                results / bench / "checkpoints" / path.name, columns=["checkpoint_step", "tokens_seen"]
            ).drop_duplicates("checkpoint_step")
            c = add_wins(c).merge(ck, on="checkpoint_step", how="left")
            if lang == "en" and c.tokens_seen.max() < 3e9:
                continue   # early-only seed (two epochs): no end state to compare
            c["cell"], c["lang"] = cell, lang
            c["model"] = cell.split("-")[0]
            c["final"] = c.checkpoint_step == c.checkpoint_step.max()
            frames.append(c[["cell", "lang", "model", "checkpoint_step", "tokens_seen", "final"] + KEY + ["mean", "slor"]])
    return pd.concat(frames, ignore_index=True)


def header(fig, title: str, subtitle: str) -> None:
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.16 / h, title, fontsize=13, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.012, 1 - 0.45 / h, subtitle, fontsize=10.5, color=INK2, va="top", ha="left")


def lang_legend(fig, extra_label=lambda lang: "") -> None:
    handles = [
        plt.Line2D([], [], color=v["color"], lw=2, marker=v["marker"], markersize=6,
                   markeredgecolor=SURFACE, markeredgewidth=1.0, label=v["label"] + extra_label(k))
        for k, v in LANG.items()
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 1 - 0.66 / fig.get_figheight()),
               ncol=2, frameon=False, handlelength=2.2, columnspacing=1.6, fontsize=10, labelcolor=INK)


def fig_trajectory(wins: pd.DataFrame, out_dir: Path, n_seeds: dict) -> None:
    d = wins[(wins.model == "gpt2_large") & (wins.category == "subject_drop")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.13, top=1 - 1.38 / 4.7, wspace=0.06)
    for ax, measure in zip(axes, ["mean", "slor"]):
        ax.grid(axis="y")
        ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for lang, style in LANG.items():
            runs = d[(d.lang == lang) & (d.tokens_seen >= 1e6)].groupby(["cell", "tokens_seen"])[measure].mean()
            g = runs.groupby("tokens_seen")
            mean, lo, hi = g.mean(), g.min(), g.max()
            ax.fill_between(mean.index, lo.values, hi.values, color=style["color"], alpha=0.15, lw=0, zorder=2)
            ax.plot(mean.index, mean.values, color=style["color"], lw=2.0, zorder=3, solid_capstyle="round")
        ax.set_xscale("log")
        ax.set_xlim(1e6, 4.5e9)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticks([1e6, 1e7, 1e8, 1e9])
        ax.set_xticklabels(["1M", "10M", "100M", "1B"])
        ax.minorticks_off()
        ax.set_title(MEASURE_NAME[measure], fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("Training tokens seen")
    axes[0].set_ylabel("Preference for the overt subject")
    header(
        fig,
        "Overt-subject preference over training: English-trained and Spanish-trained GPT-2 large",
        "Subject-drop pairs where the verb marks person and number (144 per language). Line: mean over runs. Band: range "
        "across runs. Spanish items: version 1, lowercase, unvetted.",
    )
    lang_legend(fig, lambda lang: f" (mean of {n_seeds[lang]} runs)")
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"es_vs_en_subject_drop_trajectory.{ext}", dpi=200)
    plt.close(fig)


def fig_trajectory_by_type(traj: pd.DataFrame, out_dir: Path, n_seeds: dict) -> None:
    """Eight shared sentence types over training, one averaged line per language."""
    for measure, tag in (("mean", "usual"), ("slor", "corrected")):
        fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.6), sharey=True, sharex=True)
        fig.subplots_adjust(left=0.055, right=0.99, bottom=0.09, top=1 - 1.27 / 6.6, wspace=0.07, hspace=0.24)
        for ax, (cat, label) in zip(axes.ravel(), SHARED):
            ax.grid(axis="y")
            ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
            for lang, style in LANG.items():
                d = traj[(traj.lang == lang) & (traj.category == cat) & (traj.tokens_seen >= 1e6)]
                g = d.groupby("tokens_seen")[measure]
                mean, lo, hi = g.mean(), g.min(), g.max()
                ax.fill_between(mean.index, lo.values, hi.values, color=style["color"], alpha=0.15, lw=0, zorder=2)
                ax.plot(mean.index, mean.values, color=style["color"], lw=1.9, zorder=3, solid_capstyle="round")
            ax.set_xscale("log")
            ax.set_xlim(1e6, 4.5e9)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xticks([1e6, 1e7, 1e8, 1e9])
            ax.set_xticklabels(["1M", "10M", "100M", "1B"])
            ax.minorticks_off()
            ax.set_title(label, fontsize=10, color=INK, loc="left", pad=6)
        for ax in axes[1]:
            ax.set_xlabel("Training tokens seen")
        for ax in axes[:, 0]:
            ax.set_ylabel("Preference (share of pairs)")
        header(
            fig,
            "Preference for the version containing the word over training, by sentence type: "
            "English-trained and Spanish-trained GPT-2 large",
            f"{MEASURE_NAME[measure]}. Line: mean over runs. Band: range across runs. "
            "Spanish items: version 1, lowercase, unvetted.",
        )
        lang_legend(fig, lambda lang: f" (mean of {n_seeds[lang]} runs)")
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"es_vs_en_trajectory_by_type_{tag}.{ext}", dpi=200)
        plt.close(fig)


def fig_endstate(end: pd.DataFrame, out_dir: Path) -> None:
    rows = [(cat, label) for cat, label in SHARED]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    fig.subplots_adjust(left=0.30, right=0.975, bottom=0.11, top=1 - 1.38 / 5.2, wspace=0.12)
    ypos = np.arange(len(rows))[::-1]
    for ax, measure in zip(axes, ["mean", "slor"]):
        ax.grid(axis="x")
        ax.axvline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for (cat, _), y in zip(rows, ypos):
            vals = {}
            for lang, style in LANG.items():
                v = end[(end.lang == lang) & (end.category == cat) & (end.measure == measure)].pref
                if v.empty:
                    continue
                vals[lang] = v.mean()
            if len(vals) == 2:
                ax.plot(list(vals.values()), [y, y], color=AXIS, lw=2, zorder=2, solid_capstyle="round")
            for lang, v in vals.items():
                s = LANG[lang]
                ax.plot(v, y, ls="none", marker=s["marker"], markersize=9, color=s["color"],
                        markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3, clip_on=False)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(ypos)
        ax.set_yticklabels([label for _, label in rows], color=INK)
        ax.set_title(MEASURE_NAME[measure], fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("Preference for the version with the word")
    header(
        fig,
        "Preference for the version containing the word, by sentence type, at the end of training: "
        "English-trained and Spanish-trained GPT-2 large",
        "Share of pairs where the version with the word scores higher. Mean over full-length runs. "
        "Spanish items: version 1, lowercase format, unvetted.",
    )
    lang_legend(fig)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"es_vs_en_endstate_by_type.{ext}", dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--flagged", type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    wins = load_all(args.results)
    n_seeds = wins[wins.model == "gpt2_large"].groupby("lang").cell.nunique().to_dict()
    print("runs:", n_seeds, "| n-gram cells:", wins[wins.model != "gpt2_large"].cell.nunique())

    final = wins[wins.final]
    long = final.melt(id_vars=["cell", "lang", "model"] + KEY, value_vars=["mean", "slor"],
                      var_name="measure", value_name="win").dropna(subset=["win"])
    by_cond = (long.groupby(["lang", "model", "cell", "measure", "category", "condition"])
               .win.agg(pref="mean", n="size").reset_index())
    by_cond.to_csv(args.out_dir / "endstate_by_condition.csv", index=False)
    by_cat = (long.groupby(["lang", "model", "cell", "measure", "category"])
              .win.agg(pref="mean", n="size").reset_index())
    by_cat.to_csv(args.out_dir / "endstate_by_category.csv", index=False)

    if args.flagged and args.flagged.is_file():
        flagged = pd.read_csv(args.flagged)[KEY].drop_duplicates()
        es = long[long.lang == "es"].merge(flagged.assign(flagged=True), on=KEY, how="left")
        clean = es[es.flagged.isna()]
        sens = (clean.groupby(["model", "cell", "measure", "category"]).win.agg(pref_unflagged="mean", n_unflagged="size")
                .reset_index())
        sens = sens.merge(by_cat[by_cat.lang == "es"], on=["model", "cell", "measure", "category"])
        sens.to_csv(args.out_dir / "endstate_by_category_es_flagged_removed.csv", index=False)

    traj = (wins[wins.model == "gpt2_large"]
            .groupby(["lang", "cell", "checkpoint_step", "tokens_seen", "category"])[["mean", "slor"]].mean()
            .reset_index())
    traj.to_csv(args.out_dir / "trajectory_by_category.csv", index=False)

    neural_end = by_cat[by_cat.model == "gpt2_large"]
    fig_trajectory(wins, args.out_dir, n_seeds)
    fig_trajectory_by_type(traj, args.out_dir, n_seeds)
    fig_endstate(neural_end, args.out_dir)

    show = (by_cat.groupby(["lang", "model", "measure", "category"]).pref.mean().unstack(["lang", "model", "measure"]))
    print(show.round(2).to_string())


if __name__ == "__main__":
    main()
