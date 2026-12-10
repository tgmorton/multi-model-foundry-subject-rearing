"""Extract the top-K HP configs per (arch, lang) from completed sweeps.

Writes one JSON per (arch, lang) to data/sweep_winners/<arch>_<lang>.json,
containing the top-K configs by held-out perplexity (cheap proxy from
sweep_agent_lm.py). The production launcher reads these to spawn one pod
per (HP, seed) per (arch, intervention) cell.

Usage:
    python scripts/extract_sweep_winners.py --lang en --top 5
    python scripts/extract_sweep_winners.py --lang es --top 5
    python scripts/extract_sweep_winners.py --lang es --arch gpt2_large

A trial counts only if it finished with a finite held-out perplexity: a few
sweep summaries hold the strings "NaN" / "Infinity" (diverged trials), which
are neither comparable nor usable.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import wandb

ENTITY = "thmorton-uc-san-diego"
PROJECT = "subject-drop-prod-hp"

SWEEPS = {
    "en": {
        "gpt2_small":  "d7n4xyoq",
        "gpt2_medium": "ywtdsoyd",
        "gpt2_large":  "5gici9l4",
        "bert_large":  "2pimhcbm",
        "lstm":        "mf2wmux2",
        "mamba_370m":  "ksp6lfuk",
    },
    "es": {
        # From the SWEEP_ID env of k8s/job-sweep-*-es.yaml (sweeps of
        # 2026-04-27 .. 2026-05-07). bert_large is listed for completeness;
        # every pre-2026-10-19 bert_large sweep is void (D15, MLM plateau).
        "gpt2_small":  "b7z3b1j0",
        "gpt2_medium": "trpufuad",
        "gpt2_large":  "cs1iztnl",
        "bert_large":  "heckencn",
        "lstm":        "2ipgiede",
        "mamba_370m":  "xqhqiesk",
    },
}

METRIC = "proxy/min_held_out_perplexity"


def _finite_metric(run) -> float | None:
    """The run's metric as a finite float, else None."""
    try:
        v = float(run.summary.get(METRIC))
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "es"], required=True)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--arch", action="append", default=None,
                    help="only this architecture (repeatable); default: all with a sweep id")
    ap.add_argument("--out-dir", type=Path,
                    default=Path("data/sweep_winners"))
    args = ap.parse_args()

    api = wandb.Api()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for arch, sweep_id in SWEEPS[args.lang].items():
        if args.arch and arch not in args.arch:
            continue
        sweep = api.sweep(f"{ENTITY}/{PROJECT}/{sweep_id}")
        runs = [
            r for r in sweep.runs
            if r.state == "finished" and _finite_metric(r) is not None
        ]
        runs.sort(key=_finite_metric)
        top = runs[: args.top]

        configs = []
        for rank, r in enumerate(top, 1):
            cfg = r.config or {}
            configs.append({
                "rank": rank,
                "sweep_run_id": r.id,
                "min_held_out_perplexity": _finite_metric(r),
                "learning_rate":        cfg.get("learning_rate"),
                "warmup_ratio":         cfg.get("warmup_ratio"),
                "dropout":              cfg.get("dropout"),
                "attention_dropout":    cfg.get("attention_dropout"),
                "adam_beta2":           cfg.get("adam_beta2"),
                "effective_batch_size": cfg.get("effective_batch_size"),
            })

        out_path = args.out_dir / f"{arch}_{args.lang}.json"
        out_path.write_text(json.dumps({
            "arch": arch,
            "lang": args.lang,
            "sweep_id": sweep_id,
            "selection_metric": METRIC,
            "top_k": args.top,
            "configs": configs,
        }, indent=2))
        print(f"  wrote {out_path} ({len(configs)} configs)")


if __name__ == "__main__":
    main()
