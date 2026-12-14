"""Spanish baseline runs over training, every condition of the version-2 items (provisional, unvetted).

Reads the `_traj_provisional` benchmarks (all checkpoints) and writes, for each run, checkpoint and condition,
the share of pairs in which the member containing the word scores higher, under the usual score (mean
log-probability per token) and the frequency-corrected score (SLOR; unigram sums from the Spanish unigram cell).

Charts are small multiples, one panel per condition: thin lines are runs, the thick line is their mean.
They carry a descriptive title, axis labels and nothing else.

    python -m analysis.eval_v2.es_v2_trajectories --results data/eval_results --out-dir <dir>
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import pandas as pd

from analysis.eval_v2.es_staging_summary import AXIS, GRID, INK, INK2, KEY, SURFACE, load_cell
from analysis.eval_v2.es_v2_summary import bench

CATEGORY_ORDER = ["subject_drop", "subject_drop_ambiguous", "antecedent", "embedded_drop", "conjunction", "control",
                  "expletive", "object_drop", "extraction", "postverbal_subject", "se_impersonal", "clitic_climbing"]
MEASURE_NAME = {"mean": "Usual score (mean log-probability per token)", "slor": "Frequency-corrected score (SLOR)"}
RUN, MEAN = "#86b6ef", "#104281"

plt.rcParams.update({
    "font.family": ["Arial", "Helvetica Neue", "DejaVu Sans"], "font.size": 9.5, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "pdf.fonttype": 42})


def load(results: Path, name: str) -> pd.DataFrame:
    tdir = results / f"null_subj_es_v2_{name}_traj_provisional"
    uni = load_cell(results / bench(name) / "items" / "cell_id=ngram_1-es-baseline-h0-s0.parquet")
    uni = uni[uni.checkpoint_step == uni.checkpoint_step.max()].set_index(KEY)
    rows = []
    for path in sorted((tdir / "items").glob("cell_id=gpt2_large-es-baseline-h1-s*.parquet")):
        c = load_cell(path)
        u = uni.reindex(pd.MultiIndex.from_frame(c[KEY]))
        assert (u.n_one.values == c.n_one.values).all() and (u.n_zero.values == c.n_zero.values).all(), path
        c["m_mean"] = c.lp_one / c.n_one - c.lp_zero / c.n_zero
        c["m_slor"] = (c.lp_one - u.uni_one.values) / c.n_one - (c.lp_zero - u.uni_zero.values) / c.n_zero
        c["w_mean"], c["w_slor"] = (c.m_mean > 0).astype(float), (c.m_slor > 0).astype(float)
        ck = pd.read_parquet(tdir / "checkpoints" / path.name, columns=["checkpoint_step", "tokens_seen"])
        c = c.merge(ck.drop_duplicates("checkpoint_step"), on="checkpoint_step")
        g = (c.groupby(["checkpoint_step", "tokens_seen", "category", "condition"])
             .agg(pref_usual=("w_mean", "mean"), pref_corrected=("w_slor", "mean"),
                  margin_usual=("m_mean", "mean"), margin_corrected=("m_slor", "mean"), n_pairs=("w_mean", "size"))
             .reset_index())
        g["run"], g["set"] = path.stem.replace("cell_id=", ""), name
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def grid(t: pd.DataFrame, cells: list[tuple[str, str]], ncols: int, col: str, title: str, second: str,
         out: Path, panel_label=lambda cat, cond: f"{cat}\n{cond}", panel_w: float = 2.25) -> None:
    nrows = -(-len(cells) // ncols)
    w, h = panel_w * ncols + 0.7, 1.95 * nrows + 1.45
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.6 / w, right=1 - 0.15 / w, bottom=0.55 / h, top=1 - 1.1 / h, wspace=0.08, hspace=0.5)
    for ax, (cat, cond) in zip(axes.ravel(), cells):
        d = t[(t.category == cat) & (t.condition == cond) & (t.tokens_seen >= 1e6)]
        for _, r in d.groupby("run"):
            r = r.sort_values("tokens_seen")
            ax.plot(r.tokens_seen, r[col], color=RUN, lw=0.8, alpha=0.9, zorder=2)
        m = d.groupby("tokens_seen")[col].mean()
        ax.plot(m.index, m.values, color=MEAN, lw=1.8, zorder=3, solid_capstyle="round")
        ax.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_title(panel_label(cat, cond), fontsize=8.6, color=INK, loc="left", pad=4, linespacing=1.15)
        ax.set_xscale("log")
        ax.set_xlim(1e6, 4.5e9)
        ax.set_xticks([1e6, 1e7, 1e8, 1e9])
        ax.set_xticklabels(["1M", "10M", "100M", "1B"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])
    for ax in axes.ravel()[len(cells):]:
        ax.set_visible(False)
    for ax in axes.ravel()[max(0, len(cells) - ncols):len(cells)]:
        ax.tick_params(labelbottom=True)
    fig.text(0.5, 0.12 / h, "Training tokens seen", ha="center", va="bottom", color=INK2, fontsize=10)
    fig.text(0.1 / w, 0.5, "Preference for the version containing the word", rotation=90, ha="left", va="center",
             color=INK2, fontsize=10)
    fig.text(0.6 / w, 1 - 0.16 / h, title, fontsize=13, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(0.6 / w, 1 - 0.44 / h, second, fontsize=10, color=INK2, va="top", ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=170)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    con = load(args.results, "constructed_cased")
    nat = load(args.results, "natural")
    t = pd.concat([con, nat], ignore_index=True)
    t.to_csv(args.out_dir / "es_v2_trajectories_by_condition.csv", index=False)
    n_runs = t.run.nunique()
    print(f"{n_runs} runs, {t.checkpoint_step.nunique()} checkpoints, "
          f"{t[['set', 'category', 'condition']].drop_duplicates().shape[0]} conditions, {len(t):,} rows")

    cells = (con[["category", "condition"]].drop_duplicates()
             .assign(rank=lambda d: d.category.map({c: i for i, c in enumerate(CATEGORY_ORDER)}))
             .sort_values(["rank", "condition"]))
    cells = list(zip(cells.category, cells.condition))
    lines = f"Thin lines: {n_runs} runs. Thick line: mean. Items unvetted."
    for col, tag in (("pref_usual", "mean"), ("pref_corrected", "slor")):
        grid(con, cells, 6, col,
             "Preference for the version containing the word over training, by condition: Spanish-trained GPT-2 large",
             f"{MEASURE_NAME[tag]}. Version 2 constructed items, cased format, 24 pairs per panel. {lines}",
             args.out_dir / f"es_v2_trajectories_constructed_{'usual' if tag == 'mean' else 'corrected'}")
        nat_cells = [("natural_subject", f"nat_{kind}_{p}") for kind in ("overt", "null") for p in ("1sg", "2sg", "1pl")]
        label = lambda cat, cond: ("written with the pronoun, " if "overt" in cond else "written without the pronoun, ") + cond[-3:]
        grid(nat, nat_cells, 3, col,
             "Preference for the version with the pronoun over training, real-text items: Spanish-trained GPT-2 large",
             f"{MEASURE_NAME[tag]}. 136 to 200 pairs per panel. {lines}",
             args.out_dir / f"es_v2_trajectories_real_text_{'usual' if tag == 'mean' else 'corrected'}",
             panel_label=label, panel_w=3.7)


if __name__ == "__main__":
    main()
