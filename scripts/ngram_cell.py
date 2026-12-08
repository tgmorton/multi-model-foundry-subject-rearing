#!/usr/bin/env python3
"""N-gram baseline cells: estimate order-1..5 models on a training corpus and score evaluation stimuli.

One run covers one language and condition. For each order it builds a model on growing samples of the
corpus (the "checkpoints") and scores every requested benchmark, writing the same tables an eval_v2 cell
writes (items / pairs / per_token / checkpoints, one parquet per cell under <output_root>/<benchmark>/), so
the analysis scripts read n-gram cells next to neural ones.

    cell id           ngram_<n>-<lang>-<condition>-h0-s<seed>     (h0 is a placeholder; see below)
    architecture      ngram_<n>
    checkpoint_step   tokens in the sample / 512,000, the step unit of the GPT-2 large runs
    tokens_seen       tokens the model was estimated from

Training data. The corpus is the one the neural cell of the same condition trains on,
<data_root>/manipulations/<lang>/<condition>/ (for the baseline this is the output of the identity pass, which
for English is byte-identical to raw train_90M). It is read the way the trainer reads it
(model_foundry/tokenizer/tokenize_dataset.py and model_foundry/data.py): the files the compose manifest lists,
checksums verified (top-level *.train in sorted order when there is no manifest), one sentencepiece encoding
per line, no BOS/EOS, all lines concatenated and cut into chunks of --chunk_size tokens, the short remainder
dropped. When the trainer's own chunked cache for the same corpus and tokenizer is on the volume, the chunks
are compared with it and the run stops if they differ. A
sample of T tokens is the first T / chunk_size chunks of one seeded permutation of the chunks, so samples
are nested and, like a neural run's first epoch, each is a random part of the corpus. The last checkpoint
is every chunk: one pass over the corpus. An n-gram model has no training noise; the only randomness is
which chunks a partial sample holds, and that is what s<seed> names (the full-corpus model does not depend
on it). There is no hyperparameter search, so h0 only keeps the id in the shape the tools parse.

Scoring. Exactly the quantity eval_v2 reports for a causal model: the natural-log probability of each
target token given everything before it in the item (context first, with the BOS the stimulus cache
prepends), averaged over the target's tokens. An order-n model uses the last n-1 tokens of that history
(evaluation/ngram_kn.py says what happens when fewer exist). SLOR is filled in as eval_v2 fills it: the
target's summed log probability minus its summed add-one unigram log probability over the whole training
corpus (the definition of evaluation/unigram.py), per target token. The same unigram table is used at every
checkpoint, as in eval_v2.

    python scripts/ngram_cell.py --lang en --data_root /mnt/data \\
        --benchmark null_subj_v2_condition_matched_v1=evaluation/stimuli/null-subj-v2-matched-v1 \\
        --output_root /tmp/ngram_out [--publish]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import importlib.util
import json
import logging
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.ngram_kn import KNModel  # noqa: E402

log = logging.getLogger("ngram_cell")
STEP_TOKENS = 512_000                      # tokens per optimizer step of the GPT-2 large runs
DEFAULT_SAMPLES = [512_000 * 2 ** i for i in range(8)]     # 512k ... 65.536M: the neural anchors inside epoch 1
SCORING_VERSION = "ngram-kn-v1"


def peak_rss_gb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_corpus_dir(data_root: Path, lang: str, condition: str, corpus_dir=None, allow_raw_baseline=False) -> Path:
    """The directory the neural cell of this condition trains on (scripts/production_agent.py)."""
    if corpus_dir:
        return Path(corpus_dir)
    composed = data_root / "manipulations" / lang / condition
    if (composed / "COMPOSE_MANIFEST.json").is_file():
        return composed
    raw = data_root / "raw" / lang / "train_90M"
    if condition == "baseline" and allow_raw_baseline:
        log.warning("no composed corpus at %s; using the raw corpus %s (--allow_raw_baseline)", composed, raw)
        return raw
    raise SystemExit(f"no composed corpus at {composed} (COMPOSE_MANIFEST.json missing). The neural {condition} cells "
                     f"train on that directory. For the baseline, --allow_raw_baseline uses {raw} instead.")


def corpus_files(corpus_dir: Path) -> list:
    """The files the trainer ingests, in its order: manifest-driven with checksums, else sorted top-level *.train."""
    if (corpus_dir / "COMPOSE_MANIFEST.json").is_file():
        from model_foundry.tokenizer.tokenize_dataset import _resolve_training_files
        return list(_resolve_training_files(str(corpus_dir)))
    return sorted(glob.glob(str(corpus_dir / "*.train")))


def load_token_stream(corpus_dir: Path, sp, max_lines_per_file=None, threads: int = 0) -> np.ndarray:
    """Token ids of the corpus as the trainer's chunker sees them (see the module docstring)."""
    files = corpus_files(corpus_dir)
    if not files:
        raise SystemExit(f"no *.train files in {corpus_dir}")
    parts = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            lines = fh.read().splitlines()           # as datasets' text loader splits them
        if max_lines_per_file:
            lines = lines[:max_lines_per_file]
        n = 0
        for i in range(0, len(lines), 50_000):
            ids = sp.encode(lines[i:i + 50_000], out_type=int, num_threads=threads or None)
            arr = np.fromiter((t for line in ids for t in line), dtype=np.int32)
            parts.append(arr)
            n += len(arr)
        log.info("  %s: %d lines, %d tokens", Path(f).name, len(lines), n)
    return np.concatenate(parts)


def find_trainer_cache(chunked_root: Path, corpus_hash: str, tokenizer_sha: str, chunk_size: int):
    """Directory of the trainer's chunked cache for this corpus content, tokenizer and chunk length, or None."""
    for meta_file in sorted(chunked_root.glob("*/meta.json")):
        try:
            m = json.loads(meta_file.read_text())
        except (OSError, ValueError):
            continue
        if (m.get("corpus_content_hash") == corpus_hash and m.get("tokenizer_hash") == tokenizer_sha
                and m.get("max_sequence_length") == chunk_size and not m.get("manipulation")
                and m.get("packing", "contiguous") == "contiguous"):
            return meta_file.parent
    return None


def same_as_trainer_cache(chunks: np.ndarray, cache_dir: Path) -> bool:
    """True when `chunks` equals, row for row, the dataset the trainer chunked."""
    from datasets import load_from_disk
    ds = load_from_disk(str(cache_dir))
    if len(ds) != len(chunks):
        log.error("trainer cache %s has %d chunks, this run %d", cache_dir, len(ds), len(chunks))
        return False
    col = ds.data.column("input_ids")
    start = 0
    for part in col.chunks:                                   # arrow record batches, in row order
        flat = part.flatten().to_numpy(zero_copy_only=False)
        rows = len(part)
        if len(flat) != rows * chunks.shape[1] or not np.array_equal(flat, chunks[start:start + rows].reshape(-1)):
            log.error("trainer cache %s differs from this run in rows %d-%d", cache_dir, start, start + rows - 1)
            return False
        start += rows
    return True


def resolve_stimuli(root: Path, condition: str, lang: str, ev):
    """(csv paths, manifest, manifest sha) for a condition-matched root or a plain directory of CSVs."""
    if (root / "manifest.json").is_file():
        manifest, sha = ev._validate_matched_stimuli(root, None)
        d = root / condition / lang
    else:
        manifest, sha = None, None
        d = root / lang if (root / lang).is_dir() else root
    paths = sorted(d.glob("*.csv"))
    if not paths:
        raise SystemExit(f"no stimulus CSVs under {d}")
    return paths, manifest, sha


def unigram_log_probs(stream: np.ndarray, vocab: int) -> np.ndarray:
    """Add-one unigram log probabilities of the corpus, as evaluation/unigram.py (UnigramTable) defines them."""
    counts = np.bincount(stream, minlength=vocab).astype(np.float64)
    return (np.log(counts + 1.0) - np.log(len(stream) + float(vocab))).astype(np.float32)


def score_benchmark(model: KNModel, stimuli, uni_lp: np.ndarray, cell_id: str, arch: str, condition: str, seed: int,
                    step: int, label: str):
    from evaluation.runners.per_model_runner import CheckpointItemResult, _build_pair_results
    rows = stimuli.rows
    lps = model.score_targets([e.full_token_ids for e in rows], [e.context_len for e in rows])
    items = []
    for e, lp in zip(rows, lps):
        n = len(lp)
        total = float(lp.sum()) if n else 0.0
        target_ids = [int(t) for t in e.full_token_ids[e.context_len:]]
        uni = float(uni_lp[target_ids].sum()) if n else None
        h = e.hotspot_token_index
        hot = float(lp[h - e.context_len]) if (h is not None and e.context_len <= h < e.full_len and n) else None
        items.append(CheckpointItemResult(
            cell_id=cell_id, architecture=arch, intervention=condition, rep=seed, checkpoint_step=step,
            checkpoint_path=label, item_id=e.item_id, category=e.category, condition=e.condition,
            pronoun_status=e.pronoun_status, language=e.language, target_sum_log_prob=total,
            target_mean_log_prob=(total / n) if n else 0.0, target_n_tokens=n, target_unigram_sum_log_prob=uni,
            slor=((total - uni) / n) if n else None, hotspot_log_prob=hot, per_token_log_prob=[float(x) for x in lp],
            per_token_ids=target_ids))
    return items, _build_pair_results(items)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", required=True)
    ap.add_argument("--condition", default="baseline")
    ap.add_argument("--orders", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--data_root", default="/mnt/data")
    ap.add_argument("--corpus_dir", help="default <data_root>/manipulations/<lang>/<condition>, the trainer's corpus")
    ap.add_argument("--allow_raw_baseline", action="store_true",
                    help="baseline only: use <data_root>/raw/<lang>/train_90M when the composed baseline corpus is absent")
    ap.add_argument("--check_trainer_cache", choices=["auto", "require", "off"], default="auto",
                    help="compare the chunks with the trainer's chunked cache under <data_root>/chunked: auto = when one "
                         "exists for this corpus and tokenizer, require = stop if none exists; a difference always stops the run")
    ap.add_argument("--tokenizer_dir", help="default <data_root>/tokenizers/<lang>_shared_unigram")
    ap.add_argument("--chunk_size", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the chunk permutation behind the partial samples")
    ap.add_argument("--sample_tokens", type=int, nargs="*", default=DEFAULT_SAMPLES,
                    help="sizes of the partial samples in tokens; the full corpus is always added")
    ap.add_argument("--end_state_only", action="store_true", help="only the full-corpus model")
    ap.add_argument("--with_untrained", action="store_true",
                    help="also write checkpoint 0, a uniform distribution. Off by default: every pair ties under it, and "
                         "the tables record a tie as 'null preferred', which reads as 0%% overt rather than chance")
    ap.add_argument("--benchmark", action="append", required=True, metavar="NAME=ROOT",
                    help="benchmark key and its stimulus root (condition-matched root or directory of CSVs); repeatable")
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--publish", action="store_true", help="upload the tables to s3://$REGISTRY_BUCKET/eval_results/<benchmark>/")
    ap.add_argument("--overwrite_published", action="store_true")
    ap.add_argument("--token_cache", help=".npy file to keep the tokenized stream in")
    ap.add_argument("--max_lines_per_file", type=int, help="testing: read only this many lines of each corpus file")
    ap.add_argument("--save_models", help="directory to save the full-corpus models in (npz)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s")

    spec = importlib.util.spec_from_file_location("eval_v2_cell", REPO_ROOT / "scripts" / "eval_v2_cell.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    from evaluation.output_v2 import write_cell_results
    from evaluation.stimuli_cache import build_or_load_cache
    import sentencepiece as spm

    data_root = Path(a.data_root)
    corpus_dir = resolve_corpus_dir(data_root, a.lang, a.condition, a.corpus_dir, a.allow_raw_baseline)
    tok_dir = Path(a.tokenizer_dir) if a.tokenizer_dir else data_root / "tokenizers" / f"{a.lang}_shared_unigram"
    tok_file = tok_dir / "tokenizer.model"
    sp = spm.SentencePieceProcessor()
    sp.load(str(tok_file))
    vocab = sp.get_piece_size()
    out_root = Path(a.output_root)

    # ---- stimuli
    benches = []
    for item in a.benchmark:
        name, _, root = item.partition("=")
        paths, manifest, sha = resolve_stimuli(Path(root), a.condition, a.lang, ev)
        stim = build_or_load_cache(paths, sp, tok_file, out_root / name / "stimuli_cache")
        total = sum(len(e.full_token_ids) for e in stim.rows)
        unk = sum(sum(1 for t in e.full_token_ids if t == sp.unk_id()) for e in stim.rows)
        log.info("benchmark %s: %d rows from %s, UNK %.2f%% of tokens", name, len(stim.rows), paths[0].parent, 100 * unk / max(total, 1))
        if unk > 0.10 * total:
            raise SystemExit(f"{name}: more than 10% of stimulus tokens are UNK")
        benches.append(dict(name=name, stim=stim, manifest=manifest, sha=sha))

    # ---- corpus
    t0 = time.time()
    if a.token_cache and Path(a.token_cache).is_file():
        stream = np.load(a.token_cache)
        log.info("token stream from %s: %d tokens", a.token_cache, len(stream))
    else:
        log.info("tokenizing %s", corpus_dir)
        stream = load_token_stream(corpus_dir, sp, a.max_lines_per_file, a.threads)
        if a.token_cache:
            Path(a.token_cache).parent.mkdir(parents=True, exist_ok=True)
            np.save(a.token_cache, stream)
    uni_lp = unigram_log_probs(stream, vocab)
    n_chunks = len(stream) // a.chunk_size
    chunks = stream[:n_chunks * a.chunk_size].reshape(n_chunks, a.chunk_size)
    del stream

    # ---- provenance, and the comparison with what the trainer was fed
    from model_foundry.cache_keys import _corpus_content_hash
    tok_sha = sha256_file(tok_file)
    corpus_hash = _corpus_content_hash(str(corpus_dir)) if not a.max_lines_per_file else "partial"
    cache_note = "not_checked"
    if a.check_trainer_cache != "off" and not a.max_lines_per_file:
        cache_dir = find_trainer_cache(data_root / "chunked", corpus_hash, tok_sha, a.chunk_size)
        if cache_dir is None:
            if a.check_trainer_cache == "require":
                raise SystemExit(f"no trainer cache under {data_root / 'chunked'} for this corpus and tokenizer")
            cache_note = "no_trainer_cache_found"
            log.warning("no trainer cache for this corpus and tokenizer under %s; chunks not compared", data_root / "chunked")
        elif same_as_trainer_cache(chunks, cache_dir):
            cache_note = f"equal:{cache_dir.name}"
            log.info("chunks are identical to the trainer's cache %s (%d chunks)", cache_dir, n_chunks)
        else:
            raise SystemExit(f"chunks differ from the trainer's cache {cache_dir}: not scoring")
    prov = {"corpus_dir": str(corpus_dir), "corpus_content_hash": corpus_hash, "tokenizer_sha256": tok_sha,
            "chunk_size": a.chunk_size, "n_chunks": int(n_chunks), "trainer_cache_check": cache_note,
            "git_ref": os.environ.get("GIT_REF", ""), "scoring_version": SCORING_VERSION}
    log.info("provenance: %s", json.dumps(prov))

    def content_id(order: int, tokens: int) -> str:
        """Names the model by what determines it; the full-corpus model does not depend on the seed."""
        key = [corpus_hash, tok_sha, a.chunk_size, order, tokens, a.seed if 0 < tokens < n_chunks * a.chunk_size else None,
               SCORING_VERSION]
        return hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12]

    perm = np.random.default_rng(a.seed).permutation(n_chunks)
    full_tokens = n_chunks * a.chunk_size
    sizes = [] if a.end_state_only else sorted({t for t in a.sample_tokens if 0 < t < full_tokens})
    plan = [(0, 0)] if a.with_untrained else []
    plan += [(max(1, round(t / STEP_TOKENS)), t) for t in sizes]
    plan.append((max(1, round(full_tokens / STEP_TOKENS)), full_tokens))
    assert len({s for s, _ in plan}) == len(plan), "two samples map to the same checkpoint step"
    log.info("corpus: %d tokens in %d chunks (%.0f s); vocabulary %d; checkpoints %s",
             full_tokens, n_chunks, time.time() - t0, vocab, [(s, t) for s, t in plan])

    # ---- tables: written (and published) as soon as a cell is complete, so only one cell's rows are in memory
    s3 = None
    if a.publish:
        import boto3
        if not os.environ.get("REGISTRY_BUCKET"):
            raise SystemExit("--publish needs REGISTRY_BUCKET")
        s3 = boto3.client("s3", endpoint_url=os.environ.get("AWS_ENDPOINT_URL"))

    def write_cell(b: dict, cell: str, order: int, items: list, pairs: list, steps: list) -> None:
        root = out_root / b["name"]
        write_cell_results(output_root=root, cell_id=cell, item_results=items, pair_results=pairs)
        rows = [{"cell_id": cell, "run_id": cell, "architecture": f"ngram_{order}", "lang": a.lang,
                 "intervention": a.condition, "hp_rank": 0, "seed": a.seed, "checkpoint_step": step,
                 "tokens_seen": tokens, "checkpoint_content_id": content_id(order, tokens),
                 "epoch": 1 if tokens == full_tokens else 0, "benchmark": b["name"], "scoring_version": SCORING_VERSION,
                 "stimuli_manifest_sha256": b["sha"], "stimuli_content_id": b["stim"].stimuli_id,
                 "stimuli_condition_output_sha256": json.dumps(((b["manifest"] or {}).get("conditions", {})
                                                                .get(a.condition, {}).get("output_sha256", {})), sort_keys=True)}
                for step, tokens in steps]
        (root / "checkpoints").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(root / "checkpoints" / f"cell_id={cell}.parquet", index=False)
        last_step = max(p.checkpoint_step for p in pairs)
        last = [p for p in pairs if p.checkpoint_step == last_step]
        log.info("%s %s: %d checkpoints; overt preferred at the last one %.3f by mean log probability, %.3f by SLOR",
                 b["name"], cell, len(steps), np.mean([p.prefers_overt_meanlp for p in last]),
                 np.mean([bool(p.prefers_overt_slor) for p in last]))
        if s3 is not None:
            meta = {"benchmark": b["name"], "scoring_version": SCORING_VERSION, "run_id": cell, "cell_id": cell,
                    "stimuli_manifest_sha256": b["sha"] or "", "stimuli_content_id": b["stim"].stimuli_id,
                    "corpus_content_hash": corpus_hash, "tokenizer_sha256": tok_sha,
                    "trainer_cache_check": cache_note, "git_ref": prov["git_ref"]}
            for table in ("items", "pairs", "per_token", "checkpoints"):
                f = root / table / f"cell_id={cell}.parquet"
                status = ev._upload_once(s3, os.environ["REGISTRY_BUCKET"], f, f"eval_results/{b['name']}/{table}/{f.name}",
                                         meta, overwrite=a.overwrite_published)
                log.info("%s s3://%s/eval_results/%s/%s/%s", status, os.environ["REGISTRY_BUCKET"], b["name"], table, f.name)

    # ---- models and scores
    timing = []
    for order in a.orders:
        arch = f"ngram_{order}"
        cell = f"{arch}-{a.lang}-{a.condition}-h0-s{a.seed}"
        acc = [dict(items=[], pairs=[], steps=[]) for _ in benches]
        for step, tokens in plan:
            t1 = time.time()
            if tokens == 0:                                  # no data: uniform over the vocabulary
                model = KNModel(1, vocab, 0, np.full(vocab, 1.0 / vocab))
            else:
                take = perm[: tokens // a.chunk_size] if tokens < full_tokens else slice(None)
                model = KNModel.build(chunks[take], order, vocab)
            built = time.time() - t1
            label = f"ngram:{a.lang}:{a.condition}:order{order}:tokens{tokens}:seed{a.seed}"
            for b, c in zip(benches, acc):
                items, pairs = score_benchmark(model, b["stim"], uni_lp, cell, arch, a.condition, a.seed, step, label)
                c["items"] += items
                c["pairs"] += pairs
                c["steps"].append((step, tokens))
            if tokens == full_tokens and a.save_models:
                model.save(Path(a.save_models) / f"{cell}.npz")
            size = model.nbytes() / 2 ** 30
            timing.append(dict(cell=cell, step=step, tokens=tokens, build_s=round(built, 1), score_s=round(time.time() - t1 - built, 1),
                               model_gb=round(size, 3), peak_rss_gb=round(peak_rss_gb(), 2)))
            log.info("%s step %d (%d tokens): built in %.1f s, scored in %.1f s, model %.2f GB, peak RSS %.1f GB",
                     cell, step, tokens, built, time.time() - t1 - built, size, peak_rss_gb())
            del model
        for b, c in zip(benches, acc):
            write_cell(b, cell, order, c["items"], c["pairs"], c["steps"])
        del acc

    tag = f"{a.lang}_{a.condition}_orders{''.join(map(str, a.orders))}"
    pd.DataFrame(timing).to_csv(out_root / f"ngram_timing_{tag}.csv", index=False)
    (out_root / f"ngram_provenance_{tag}.json").write_text(json.dumps(prov, indent=2))
    log.info("done: %d cells x %d benchmarks; peak RSS %.1f GB; total %.0f s", len(a.orders), len(benches), peak_rss_gb(), time.time() - t0)


if __name__ == "__main__":
    main()
