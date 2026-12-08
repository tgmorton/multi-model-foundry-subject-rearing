"""Figures comparing n-gram and neural learners on the pronoun-removal corpora.

Input is the output of `ngram_vs_neural_table.py` (`pref_by_decile.csv`,
`pair_wins.parquet`). Preference is decile-balanced: the mean over the ten item
deciles of the share of pairs won by the overt form.

    python -m analysis.ngram.plot_ngram_vs_neural \
        --table-dir analysis/eval_v2/figures/ngram_baselines

Writes fig1..fig5 as PNG and PDF next to the tables.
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

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e9e8e3"
AXIS = "#c4c3bc"

# n-gram family: one hue, light to dark by order. Neural models: their own hues.
SERIES = {
    "ngram_1": dict(label="Unigram", color="#86b6ef", marker="o", lw=1.8, z=2),
    "ngram_3": dict(label="3-gram", color="#2a78d6", marker="o", lw=1.8, z=3),
    "ngram_5": dict(label="5-gram", color="#0d366b", marker="o", lw=1.8, z=4),
    "lstm": dict(label="LSTM", color="#1baf7a", marker="D", lw=2.2, z=5),
    "gpt2_large": dict(label="GPT-2 large", color="#eb6834", marker="s", lw=2.2, z=6),
}
ARMS = [
    ("rand", "Removed at random"),
    ("robbi", "Most recoverable removed first"),
    ("robbianti", "Least recoverable removed first"),
]
MEASURE_NAME = {"mean": "usual score", "slor": "frequency-corrected score"}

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
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "pdf.fonttype": 42,
    }
)


def balanced(by_decile: pd.DataFrame) -> pd.DataFrame:
    """Decile-balanced preference per (arch, arm, level, measure), seeds averaged."""
    per_seed = (
        by_decile.groupby(["arch", "arm", "level", "seed", "measure"]).pref.mean().reset_index()
    )
    return per_seed.groupby(["arch", "arm", "level", "measure"]).pref.mean().reset_index()


def arm_curve(bal: pd.DataFrame, arch: str, arm: str, measure: str) -> pd.Series:
    """Preference by % removed for one arm, with the shared 0% and 100% ends."""
    d = bal[(bal.arch == arch) & (bal.measure == measure)]
    d = d[d.arm.isin([arm, "none", "all"])]
    return d.set_index("level").pref.sort_index()


HEAD_IN = 1.38  # height reserved above the panels for title, note and legend


def panel_top(fig) -> float:
    return 1 - HEAD_IN / fig.get_figheight()


def header(fig, title: str, subtitle: str) -> None:
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.16 / h, title, fontsize=14, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.012, 1 - 0.47 / h, subtitle, fontsize=10, color=INK2, va="top", ha="left")


def legend(fig, archs, extra=()) -> None:
    y = 1 - 0.66 / fig.get_figheight()
    handles = [
        plt.Line2D(
            [], [], color=SERIES[a]["color"], lw=SERIES[a]["lw"], marker=SERIES[a]["marker"],
            markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.0, label=SERIES[a]["label"],
        )
        for a in archs
    ]
    handles += list(extra)
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.006, y), ncol=len(handles),
        frameon=False, handlelength=2.2, columnspacing=1.6, fontsize=10, labelcolor=INK,
    )


def draw(ax, x, y, arch: str, marker_at=None, **kw) -> None:
    s = SERIES[arch]
    x = np.asarray(x)
    y = np.asarray(y)
    ax.plot(x, y, color=s["color"], lw=s["lw"], zorder=s["z"], solid_capstyle="round", **kw)
    keep = np.ones(len(x), bool) if marker_at is None else np.isin(x, marker_at)
    ax.plot(
        x[keep], y[keep], ls="none", marker=s["marker"], markersize=6, color=s["color"],
        markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=s["z"] + 0.5,
    )


def pref_axis(ax, label: bool) -> None:
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.axhline(0.5, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    if label:
        ax.set_ylabel("Preference for the overt subject")


def save(fig, out_dir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200)
    plt.close(fig)


def fig_dose(bal, out_dir: Path, measure: str, archs, name: str, title: str, note: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.125, top=panel_top(fig), wspace=0.07)
    decades = list(range(0, 101, 10))
    for ax, (arm, arm_title) in zip(axes, ARMS):
        for arch in archs:
            c = arm_curve(bal, arch, arm, measure)
            draw(ax, c.index, c.values, arch, marker_at=decades)
        pref_axis(ax, label=ax is axes[0])
        ax.set_title(arm_title, fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlim(-3, 103)
        ax.set_xticks(range(0, 101, 20))
        ax.set_xlabel("Subject pronouns removed from training (%)")
    axes[0].text(-1.5, 0.485, "no preference", fontsize=8.5, color=INK2, ha="left", va="top")
    if "ngram_1" in archs:
        axes[0].text(31, 0.765, "Unigram", fontsize=9.5, color=INK, ha="left", va="top")
    header(fig, title, note)
    legend(fig, archs)
    save(fig, out_dir, name)


def order_effect(items: pd.DataFrame, arch: str, measure: str) -> pd.DataFrame:
    """Least-first minus most-first, decile-balanced, with an item-sampling 95% interval."""
    d = items[(items.arch == arch) & items.arm.isin(["robbi", "robbianti"])]
    wide = d.pivot_table(index=["level", "decile", "item_id"], columns="arm", values=measure)
    diff = (wide.robbianti.astype(float) - wide.robbi.astype(float)).dropna()
    g = diff.groupby(["level", "decile"])
    per = pd.DataFrame({"m": g.mean(), "v": g.var(ddof=1) / g.size()})
    out = per.groupby("level").agg(effect=("m", "mean"), se=("v", lambda v: np.sqrt(v.sum()) / len(v)))
    return out


def fig_order(items, out_dir: Path) -> None:
    archs = ["ngram_3", "ngram_5", "lstm", "gpt2_large"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.125, top=panel_top(fig), wspace=0.06)
    for ax, measure in zip(axes, ["mean", "slor"]):
        ax.axhline(0, color=INK2, lw=0.9, zorder=1)
        for arch in archs:
            e = order_effect(items, arch, measure)
            e = e[e.index <= 90]
            ax.fill_between(
                e.index, e.effect - 1.96 * e.se, e.effect + 1.96 * e.se,
                color=SERIES[arch]["color"], alpha=0.13, lw=0, zorder=1.5,
            )
            draw(ax, e.index, e.effect.values, arch)
        ax.set_title(MEASURE_NAME[measure].capitalize(), fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_ylim(-0.16, 0.16)
        ax.set_yticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15])
        ax.set_yticklabels(["−0.15", "−0.10", "−0.05", "0", "+0.05", "+0.10", "+0.15"])
        ax.set_xticks(range(10, 91, 10))
        ax.set_xlim(6, 94)
        ax.set_xlabel("Subject pronouns removed from training (%)")
    axes[0].set_ylabel("Least-first minus most-first")
    axes[0].text(7, 0.148, "least-first keeps more pronoun preference", fontsize=8.5, color=INK2, va="top")
    axes[0].text(7, -0.148, "least-first loses more", fontsize=8.5, color=INK2, va="bottom")
    header(
        fig,
        "Subtracting word frequency shrinks the gap between the two removal orders in every model",
        "Difference in overt-subject preference between the two ordered arms, same test pairs. "
        "Bands: 95% interval over test pairs (not over training runs).",
    )
    legend(fig, archs)
    save(fig, out_dir, "fig3_order_effect")


def fig_deciles(by_decile, out_dir: Path) -> None:
    archs = ["ngram_3", "ngram_5", "lstm", "gpt2_large"]
    d = by_decile[by_decile.measure == "slor"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.085, top=panel_top(fig), wspace=0.07, hspace=0.20)
    for r, level in enumerate([50, 90]):
        for c, (arm, arm_title) in enumerate(ARMS):
            ax = axes[r, c]
            for arch in archs:
                s = d[(d.arch == arch) & (d.arm == arm) & (d.level == level)]
                s = s.groupby("decile").pref.mean()
                draw(ax, s.index, s.values, arch)
            pref_axis(ax, label=c == 0)
            ax.set_xticks(range(10))
            ax.set_xlim(-0.4, 9.4)
            if r == 0:
                ax.set_title(arm_title, fontsize=10.5, color=INK, loc="left", pad=8)
            ax.text(
                9.3, 0.04, f"{level}% removed", fontsize=9.5, color=INK2, ha="right", va="bottom",
                fontweight="bold",
            )
            if r == 1:
                ax.set_xlabel("Test-item decile (0 = easiest to recover, 9 = hardest)")
    axes[1, 2].text(8.75, 0.20, "GPT-2 large", fontsize=9.5, color=INK, ha="right", va="top")
    axes[1, 2].text(8.9, 0.50, "n-grams", fontsize=9.5, color=INK, ha="right", va="bottom")
    header(
        fig,
        "Every model loses the pronoun most on the kind of item removed; GPT-2 large most sharply on the hardest",
        "Overt-subject preference by how recoverable the test item's pronoun is. Frequency-corrected score. "
        "About 270 pairs per point; one neural run per panel.",
    )
    legend(fig, archs)
    save(fig, out_dir, "fig4_by_item_decile")


def fig_zoom(bal, out_dir: Path) -> None:
    ngrams = ["ngram_1", "ngram_3", "ngram_5"]
    neural = ["lstm", "gpt2_large"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.6), sharey=True)
    fig.subplots_adjust(left=0.062, right=0.985, bottom=0.125, top=panel_top(fig), wspace=0.07)
    for ax, (arm, arm_title) in zip(axes, ARMS):
        for arch in ngrams:
            c = arm_curve(bal, arch, arm, "mean")
            c = c[c.index >= 90]
            draw(ax, c.index, c.values, arch)
        for arch in neural:
            c = arm_curve(bal, arch, arm, "mean")
            c = c[c.index >= 90]
            s = SERIES[arch]
            ax.plot(
                c.index, c.values, ls="none", marker=s["marker"], markersize=8.5,
                markerfacecolor=SURFACE, markeredgecolor=s["color"], markeredgewidth=2.0, zorder=7,
            )
        pref_axis(ax, label=ax is axes[0])
        ax.set_title(arm_title, fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlim(89.5, 100.5)
        ax.set_xticks(range(90, 101))
        ax.set_xlabel("Subject pronouns removed from training (%)")
    extra = [
        plt.Line2D(
            [], [], ls="none", marker=SERIES[a]["marker"], markersize=8.5, markerfacecolor=SURFACE,
            markeredgecolor=SERIES[a]["color"], markeredgewidth=2.0,
            label=f"{SERIES[a]['label']} (90 and 100 only so far)",
        )
        for a in neural
    ]
    header(
        fig,
        "From 90% to 100% removed, n-grams lose the pronoun gradually, with no sudden threshold",
        "N-gram models at every level from 90 to 100%. Usual score. "
        "The 27 GPT-2 large runs at 91-99% are still training.",
    )
    legend(fig, ngrams, extra=extra)
    save(fig, out_dir, "fig5_90_to_100")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-dir", required=True, type=Path)
    args = ap.parse_args()
    by_decile = pd.read_csv(args.table_dir / "pref_by_decile.csv")
    items = pd.read_parquet(args.table_dir / "pair_wins.parquet")
    bal = balanced(by_decile)

    fig_dose(
        bal, args.table_dir, "mean", ["ngram_1", "ngram_3", "ngram_5", "lstm", "gpt2_large"],
        "fig1_dose_response_usual",
        "A 3-gram model follows GPT-2 large as pronouns are removed",
        "Overt-subject preference on the baseline decile-graded test set (2,740 pairs, deciles weighted "
        "equally). Usual score: mean log-probability per token.",
    )
    fig_dose(
        bal, args.table_dir, "slor", ["ngram_3", "ngram_5", "lstm", "gpt2_large"],
        "fig2_dose_response_corrected",
        "The match holds after subtracting word frequency",
        "Same test set and models. Frequency-corrected score: each word's unigram log-probability is "
        "subtracted. A unigram model scores zero by construction.",
    )
    fig_order(items, args.table_dir)
    fig_deciles(by_decile, args.table_dir)
    fig_zoom(bal, args.table_dir)


if __name__ == "__main__":
    main()
