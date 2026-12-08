# N-gram baselines (orders 1 to 5)

Built 2026-12-08 on branch `feat/ngram-baselines`. The English and Spanish baseline cells ran on the cluster
that day and are on S3; their tables equal the local runs. The cells for the Study 2 removal corpora and the
Study 1 interventions are prepared and tested locally, not launched.

## What it does

`scripts/ngram_cell.py` takes one language and one condition. The condition is the name of a composed corpus
directory (`baseline`, `impoverish_case`, `pdrop2_rand50_base`, ...). It estimates five models (unigram to
5-gram) on that corpus, at nine growing sample sizes or at the end state only, scores the benchmarks with the
eval_v2 measure, and writes the eval_v2 tables (`items`, `pairs`, `per_token`, `checkpoints`), one parquet per
cell. Cells are named `ngram_<n>-<lang>-<condition>-h0-s0`, for example `ngram_3-en-pdrop2_rand50_base-h0-s0`,
so they sort beside the neural cells of the same corpus.

Files: `evaluation/ngram_kn.py` (the model), `scripts/ngram_cell.py` (corpus, checkpoints, scoring, tables,
upload), `scripts/ngram_benchmarks.py` (which corpora, which benchmarks, which stimulus rendering),
`scripts/render_ngram_job.py` (Job YAML), `evaluation/tests/test_ngram_kn.py` (26 tests).

## Choices

| Topic | Choice | Why |
|---|---|---|
| Estimator, orders 2-5 | Interpolated modified Kneser-Ney (Chen & Goodman 1999): corpus counts at the top order, continuation counts below, three discounts per order from the count-of-counts, lowest level mixed with the uniform distribution. Nothing pruned. | The standard strong n-gram baseline and what KenLM's `lmplz` computes. |
| Implementation | Our own, in numpy (`evaluation/ngram_kn.py`), not KenLM. | KenLM is not on the laptop or in the pod image and needs a compiler and boost. The numpy version is checked against a slow dictionary implementation, a case worked by hand, and the requirement that every distribution sums to 1. |
| Order 1 | Unigram relative frequency with add-one smoothing. | Plain frequencies, as asked; add-one so a piece absent from a small sample still gets a score. It is the same table eval_v2 uses for SLOR. |
| Tokens | The shared sentencepiece tokenizer of the neural models (`tokenizers/<lang>_shared_unigram`). | Same pieces, so scores are per the same tokens. |
| Training text | `manipulations/<lang>/<condition>/`, the directory the neural cell trains on, read with the trainer's own file resolver (compose manifest, checksums verified). For English the baseline directory is byte-identical to raw `train_90M` (checked against the manifest checksums). | "Baseline" for the neural models is the output of the identity pass, not the raw directory. |
| Chunks | One encoding per line, no BOS or EOS, lines concatenated, cut every 1,000 tokens, remainder dropped: the trainer's chunker. If the trainer's chunked cache for the same corpus and tokenizer is on the volume, the run compares all chunks with it and stops on any difference. | The n-gram models then see exactly the token chunks the neural models see. |
| Chunks, wave jobs | `--source cache_or_text`: the chunks are read from the trainer's chunked cache itself (found by the trainer's own cache key and checked against the cache's record of corpus content and tokenizer); the text is tokenized only when no cache exists. | Same input by construction, and it removes six minutes per pod in which the pod used a tenth of its memory request. On the English baseline the two sources give identical log probabilities at all nine checkpoints. |
| Stimulus rendering | Each benchmark is read in the rendering for the cell's intervention, by eval_v2's rule: `pdrop2_<order><percent>_<short>` maps to the long name of `<short>` (`base` is `baseline`), anything else is its own name. A root without that rendering stops the run. | The neural cells are scored that way. The resulting stimulus ids equal the neural cells' for every condition prepared here. |
| Benchmarks | Chosen from the condition when `--benchmark` is not given: baseline-rendered cells get the matched set (v1) and the four test_10M sets; an intervention gets the matched set (v2 for enrichment, the fixed items; v1 otherwise) and the decile set built with its own rater. | What the neural cells of each condition are scored on. |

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
  state, because the model is that table. When the chunks come from the trainer's cache the table is counted
  over the chunks and misses the last partial chunk (under 1,000 tokens); on the English baseline that moved no
  SLOR by more than 0.001 and flipped none of 69,712 pair preferences.
- **Not in the run registry.** There is no training run; the cells exist only as result tables. Provenance
  (corpus content hash, tokenizer hash, commit, result of the chunk comparison) is in the S3 object metadata
  and in the pod log.
- **`stimuli_condition_output_sha256`** holds the hashes of the rendering actually scored. For Study 2 cells the
  neural sidecars leave it empty (they look the hashes up under the corpus slug); `stimuli_content_id` is the
  column that is equal between an n-gram cell and a neural cell scored on the same items.

## Cells and jobs

| Job | Cells | Checkpoints | Benchmarks |
|---|---|---|---|
| `thomas-ngram-en-baseline-v1` (ran 2026-12-08) | `baseline` | 9 | matched v1, `test10m_robbi_v1`, `test10m_robbi_nat_traj_v1`, `test10m_rater_base_s18500_v1`, `test10m_verbpos_v1` |
| `thomas-ngram-es-baseline-v1` (ran 2026-12-08) | `baseline` (Spanish) | 9 | `null_subj_v2_es_staging_provisional` |
| `thomas-ngram-en-pdrop2-base-v1` (Indexed, 55 pods) | `pdrop2_{rand,robbi,robbianti}{10,...,90,91,...,99}_base`, `pdrop2_all100_base` | end state | the same five as the English baseline, baseline rendering |
| `thomas-ngram-en-study1-v1` (Indexed, 4 pods) | `impoverish_case`, `lemmatize_verbs`, `remove_expletive_sentences`, `enrich_verbal_morphology` | 9 | matched v1 (v2 for enrichment) and `test10m_rater_{impcase_s21501,lemverb_s7000,rmexpl_s14000,enrichvm}_v1`, each in its own rendering |

Each of the last two jobs gives five cells per corpus (orders 1 to 5): 275 and 20 cells. All 59 corpora have a
compose manifest and a trainer chunk cache for the shared tokenizer on the volume (checked 2026-12-08).

```bash
~/.cache/subject-drop/overnight/ngram/go.sh dry                 # both waves: render, server-side dry run
~/.cache/subject-drop/overnight/ngram/go.sh go                  # create both Indexed Jobs (commit must be on GitHub)
kubectl -n lemn-lab patch job thomas-ngram-en-pdrop2-base-v1 --type=merge -p '{"spec":{"parallelism":12}}'
```

Results go to `s3://thomas-subject-drop-artifacts/eval_results/<benchmark>/<table>/cell_id=<cell>.parquet`,
next to the neural cells. A cell whose tables are all on S3 already is left alone and not recomputed; a table
that exists with different content stops the pod. `OVERWRITE=1` replaces instead.

## Cost on the cluster (2026-12-08)

| | English baseline pod | Spanish baseline pod |
|---|---|---|
| Whole run after start-up | 12 min 20 s | 11 min 8 s |
| Tokenizing (two threads) | 3 min 21 s | about 4 min, with the search below |
| Finding and comparing the trainer's cache | 3 min 15 s; most of it is probably the read of every `meta.json` under `chunked/` (the same scan from another pod ran past 170 s) | none exists yet for Spanish |
| Models, scoring, uploads | 5 min 43 s | 6 min 50 s (slower node: 106 s for the 5-gram) |
| Peak resident memory | 7.7 GiB | 8.2 GiB |
| CPU | 0.86 core mean, 1.0 max in the model phase | 0.98 mean, 1.65 while tokenizing |

Both asked for 2 CPU / 16Gi and read as 10% of memory for the six minutes before the first model. The cache is
now found by computing the trainer's key (no directory scan), and the wave pods read chunks from the cache and
do not tokenize. Wave pods ask for **1 CPU / 10Gi, limit = request**: 1.8 GiB above the largest peak seen.
Expected per pod: about 0.9 core; memory under 2 GiB for the first two minutes or so (start-up and loading),
then 2 to 7.7 GiB, about a third of the request over the pod's life; 4 to 7 minutes for an end-state pod, 6 to
10 for a Study 1 pod. Parallelism is the number of pods that can be below the 20% memory line at once, so
`go.sh` starts the removal wave at 3 and the intervention wave at 1 (4 together), and refuses if pods already
outside the bands would make the total pass 4. At 3 the 55 removal corpora take about an hour and forty
minutes; widened to 12 once the first pods are past loading, about half an hour.

Local check of an end-state run from the cache (stand-in corpus): 1 min 46 s, 50 MB of tables per corpus, so
about 2.8 GB on S3 for the 55 corpora.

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

## Cluster check of the baseline cells

- The unit tests (23 at that commit) passed in the pod image (Python 3.11, pandas 3.0.2).
- English: the pod's chunks were identical to the trainer's cache `e2a5db7ae7fc` (all 128,069). All 100 tables
  on S3 (3.9M rows) equal the local run: every float within 3e-14, every other column identical, no preference
  flipped. The parquet files are not byte-identical (pandas 3 against 2.3, last-bit float differences).
- Spanish: the composed `manipulations/es/baseline/` has the same content hash as raw `train_90M`, and the pod's
  tables equal the local raw run within 3e-14.

## Not verified

- The wave jobs have not run. The new code paths (chunks from the cache, the direct cache lookup, the skip of
  cells already on S3, the Indexed pod script) were exercised locally with stand-in data and with read-only
  calls to S3, not in a pod.
- Memory of the removal and intervention corpora. The sizes come from the two baseline corpora; a corpus with
  many more distinct 5-grams (enrichment is the likeliest) would peak higher.
- How NRP counts a pod that is under the 20% memory line only while it starts.
- The Spanish stimuli are the staging set under audit, and no Spanish trainer cache existed to compare with.
