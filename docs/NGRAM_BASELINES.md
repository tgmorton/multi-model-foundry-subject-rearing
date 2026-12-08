# N-gram baselines (orders 1 to 5)

Built 2026-12-08 on branch `feat/ngram-baselines`. Tested locally on the full English and Spanish corpora;
nothing has been run on the cluster and nothing is on S3 yet.

## What it does

`scripts/ngram_cell.py` takes one language and one condition. It estimates five models (unigram to 5-gram) on
the corpus the neural cell of that condition trains on, at nine growing sample sizes, scores every benchmark
with the eval_v2 measure, and writes the eval_v2 tables (`items`, `pairs`, `per_token`, `checkpoints`), one
parquet per cell. Cells are named `ngram_<n>-<lang>-<condition>-h0-s0`, for example `ngram_3-en-baseline-h0-s0`.

Files: `evaluation/ngram_kn.py` (the model), `scripts/ngram_cell.py` (corpus, checkpoints, scoring, tables,
upload), `scripts/render_ngram_job.py` (Job YAML), `evaluation/tests/test_ngram_kn.py` (23 tests).

## Choices

| Topic | Choice | Why |
|---|---|---|
| Estimator, orders 2-5 | Interpolated modified Kneser-Ney (Chen & Goodman 1999): corpus counts at the top order, continuation counts below, three discounts per order from the count-of-counts, lowest level mixed with the uniform distribution. Nothing pruned. | The standard strong n-gram baseline and what KenLM's `lmplz` computes. |
| Implementation | Our own, in numpy (`evaluation/ngram_kn.py`), not KenLM. | KenLM is not on the laptop or in the pod image and needs a compiler and boost. The numpy version is checked against a slow dictionary implementation, a case worked by hand, and the requirement that every distribution sums to 1. |
| Order 1 | Unigram relative frequency with add-one smoothing. | Plain frequencies, as asked; add-one so a piece absent from a small sample still gets a score. It is the same table eval_v2 uses for SLOR. |
| Tokens | The shared sentencepiece tokenizer of the neural models (`tokenizers/<lang>_shared_unigram`). | Same pieces, so scores are per the same tokens. |
| Training text | `manipulations/<lang>/<condition>/`, the directory the neural cell trains on, read with the trainer's own file resolver (compose manifest, checksums verified). For English the baseline directory is byte-identical to raw `train_90M` (checked against the manifest checksums). | "Baseline" for the neural models is the output of the identity pass, not the raw directory. |
| Chunks | One encoding per line, no BOS or EOS, lines concatenated, cut every 1,000 tokens, remainder dropped: the trainer's chunker. If the trainer's chunked cache for the same corpus and tokenizer is on the volume, the run compares all chunks with it and stops on any difference. | The n-gram models then see exactly the token chunks the neural models see. |

## Boundaries

- **Training.** An n-gram is counted only when all its tokens lie in one 1,000-token chunk. N-grams therefore
  run across line and sentence ends (as the neural models' context does) and never across a chunk boundary
  (which a neural model never sees across either). No start or end symbols are added.
- **Scoring.** The same quantity eval_v2 reports for a causal model: the natural-log probability of each target
  token given everything before it in the item (the context, then earlier target tokens), averaged over the
  target's tokens. An order-n model uses the last n-1 of those tokens. The stimulus cache puts a BOS token at
  the start of every item; BOS never occurs in training, so a history that reaches it, or an item with fewer
  than n-1 tokens of history, falls back to the longest history the model does have. That is what Kneser-Ney
  backoff does for any unseen context.

## Checkpoints, and reading the cells next to neural runs

- **Samples.** A "checkpoint" is a model estimated from the first T tokens' worth of chunks of one seeded
  shuffle of the chunks, for T = 512k, 1.024M, ... 65.536M (the GPT-2 large anchor steps 1, 2, 4, ... 128),
  and then the whole corpus (English 128.069M tokens, Spanish 113.991M): one pass. Samples are nested.
- **Join on `tokens_seen`.** `checkpoint_step` is tokens / 512,000, the GPT-2 large step unit, so the English
  end state is step 250 (the neural anchor nearest one epoch is 256). Other architectures and the Spanish runs
  may use another step size; `tokens_seen` is the common axis.
- **No untrained checkpoint by default.** With no data every pair ties, and the tables record a tie as "null
  preferred". `--with_untrained` writes it anyway.
- **No seeds.** An n-gram model has no training noise. There is one cell per order, `s0`, and it should be drawn
  as a single line with no seed band. The seed only names which chunks the partial samples hold; the
  full-corpus model does not depend on it (its `checkpoint_content_id` is the same for any seed). To see how
  much the early checkpoints move with the sample, rerun with `--seed 1`, `--seed 2`.
- **`h0`** is a placeholder so the id parses; there are no hyperparameters.
- **SLOR** is filled in for every benchmark, with the add-one unigram table of the whole corpus (identical to the
  S3 table eval_v2 uses: the sums match the GPT-2 large cell exactly). For `ngram_1` it is meaningless at the end
  state, because the model is that table.
- **Not in the run registry.** There is no training run; the cells exist only as result tables. Provenance
  (corpus content hash, tokenizer hash, commit, result of the chunk comparison) is in the S3 object metadata
  and in the pod log.
- **Other conditions** work the same way (`--condition impoverish_case` and so on) but were not asked for or run.

## Running

```bash
~/.cache/subject-drop/overnight/ngram/go.sh dry      # render YAML, server-side dry run, creates nothing
~/.cache/subject-drop/overnight/ngram/go.sh go       # one CPU pod per language; needs the commit on GitHub
```

Results go to `s3://thomas-subject-drop-artifacts/eval_results/<benchmark>/<table>/cell_id=<cell>.parquet`,
next to the neural cells. English benchmarks: `null_subj_v2_condition_matched_v1`, `null_subj_test10m_robbi_v1`,
`null_subj_test10m_robbi_nat_traj_v1`, `null_subj_test10m_rater_base_s18500_v1`, `null_subj_test10m_verbpos_v1`.
Spanish: `null_subj_v2_es_staging_provisional` (the unaudited staging stimuli; treat as provisional).

Spanish needs `manipulations/es/baseline/` to be composed (on 2026-12-08 only `_train/` and `_pool/` were
there). Until it is, the Spanish pod stops at once with a message; `ALLOW_RAW_ES=1 go.sh go es` uses raw
`train_90M` instead, which is only the same thing if the identity pass leaves Spanish unchanged as it does English.

## Cost (laptop, one process, 2026-12-08)

| | English | Spanish |
|---|---|---|
| Corpus | 128,069,000 tokens, 128,069 chunks | 113,991,000 tokens, 113,991 chunks (raw `train_90M`) |
| Scored | 5 benchmarks, 34,856 rows, 9 checkpoints, 5 orders | 1 benchmark, 1,392 rows, 9 checkpoints, 5 orders |
| Wall time, whole job | 5 min 0 s | 3 min 48 s |
| CPU | 1.0 core on average | 1.0 core on average |
| 5-gram of the whole corpus | built in 33 s, 4.25 GB in memory | built in 37 s, 4.98 GB |
| Peak memory | 10.2 GB physical footprint (5.8 GB resident) | 9.9 GB footprint (6.3 GB resident) |
| Result tables | 264 MB | 8 MB |

The footprint is macOS's own figure and counts freed memory the allocator has not handed back; Linux should peak
lower. The pods ask for 2 CPU and 16Gi (limit = request). On cluster CPUs allow 10 to 20 minutes per pod.

The 5-gram does not fit in a single 64-bit sort key with a 50k vocabulary. It is sorted on the first token by
radix and then within each first-token bucket, which took the whole-corpus 5-gram build from 270 s to 33 s and
gives identical tables (checked on all 1.57M English rows).

## Local results (not published; full corpora)

Share of pairs where the overt version scores higher, at the end state.

| Benchmark (pairs) | Measure | 1-gram | 2-gram | 3-gram | 4-gram | 5-gram |
|---|---|---|---|---|---|---|
| `null_subj_v2_condition_matched_v1` (576) | mean log prob | 0.944 | 0.845 | 0.859 | 0.849 | 0.854 |
| | SLOR | n/a | 0.545 | 0.568 | 0.549 | 0.556 |
| `null_subj_test10m_robbi_v1` (6,379) | mean log prob | 0.924 | 0.987 | 0.987 | 0.985 | 0.985 |
| | SLOR | n/a | 0.946 | 0.959 | 0.955 | 0.957 |
| `null_subj_test10m_robbi_nat_traj_v1` (2,877) | mean log prob | 0.912 | 0.988 | 0.985 | 0.983 | 0.983 |
| | SLOR | n/a | 0.938 | 0.954 | 0.950 | 0.953 |
| `null_subj_test10m_rater_base_s18500_v1` (6,024) | mean log prob | 0.897 | 0.984 | 0.986 | 0.983 | 0.985 |
| | SLOR | n/a | 0.941 | 0.956 | 0.952 | 0.955 |
| `null_subj_test10m_verbpos_v1` (1,572) | mean log prob | 0.809 | 0.982 | 0.983 | 0.982 | 0.983 |
| | SLOR | n/a | 0.959 | 0.959 | 0.961 | 0.962 |
| Spanish staging, provisional (696) | mean log prob | 0.737 | 0.408 | 0.464 | 0.461 | 0.458 |
| | SLOR | n/a | 0.303 | 0.346 | 0.335 | 0.333 |

For reference, GPT-2 large baseline (seed 137) on the matched set: 0.922 at step 128, 0.939 at step 256,
0.872 at the end; by SLOR 0.401, 0.613, 0.696. Matched-set 5-gram by category: expletive 1.00, embedded 0.98,
extraction 0.98, subject drop 0.90, conjunction 0.85, object drop 0.83, control 0.27.

Two things to keep in mind when these are plotted next to neural models:

- On the matched set the unigram model already prefers the overt version in 94% of pairs under mean log
  probability, more than any neural end state (GPT-2 large 0.87, LSTM 0.90). The measure rewards the extra
  frequent pronoun token. SLOR removes that: n-grams 0.55-0.57, neural end states about 0.68-0.70.
- On the sets sampled from test_10M, a bigram is enough to prefer the overt version in 98% of pairs.

## Not verified

- The code has not run in the pod image (Python 3.11, pandas 3.0; local tests used Python 3.9, pandas 2.3,
  same numpy). The pod runs the unit tests first if pytest is in the image.
- Memory on Linux. The estimate comes from macOS's peak memory footprint.
- The Spanish corpus the neural baseline will train on does not exist yet, so the Spanish numbers here are from
  raw `train_90M`, and there is no trainer cache to compare the Spanish chunks with.
- The Spanish stimuli are the staging set under audit.
- For English, the comparison with the trainer's chunked cache was done on a sample from the laptop (first
  2,000, last 2,000 and every 97th chunk, same hashes, same count of 128,069); the pod compares all of them.
