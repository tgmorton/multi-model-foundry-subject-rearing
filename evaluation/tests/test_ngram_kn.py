"""Tests for the Kneser-Ney n-gram baselines (evaluation/ngram_kn.py)."""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict

from pathlib import Path

import numpy as np
import pytest

from evaluation.ngram_kn import KNModel


# ---------------------------------------------------------------- reference implementation (dictionaries)
def _ref_discounts(values):
    n = [sum(1 for a in values if a == r) for r in (1, 2, 3, 4)]
    d = [0.0, 0.0, 0.0, 0.0]
    good = all(x > 0 for x in n)
    if good:
        y = n[0] / (n[0] + 2.0 * n[1])
        d = [0.0, 1 - 2 * y * n[1] / n[0], 2 - 3 * y * n[2] / n[1], 3 - 4 * y * n[3] / n[2]]
        good = all(0 < d[r] < r for r in (1, 2, 3))
    if not good:
        v = n[0] / (n[0] + 2.0 * n[1]) if n[0] and n[1] else 0.75
        d = [0.0, v, v, v]
    return d


class RefKN:
    """Interpolated modified Kneser-Ney written the slow, obvious way."""

    def __init__(self, chunks, order, vocab):
        self.order, self.vocab = order, vocab
        grams = Counter()
        for ch in chunks:
            for i in range(len(ch) - order + 1):
                grams[tuple(ch[i:i + order])] += 1
        self.levels = {}
        counts = dict(grams)
        for k in range(order, 0, -1):
            d = _ref_discounts(list(counts.values()))
            by_ctx = defaultdict(dict)
            for g, a in counts.items():
                by_ctx[g[:-1]][g[-1]] = a
            self.levels[k] = (by_ctx, d)
            left = defaultdict(set)
            for g in counts:
                left[g[1:]].add(g[0])
            counts = {g: len(s) for g, s in left.items()}

    def prob(self, history, w):
        history = tuple(history)
        p = None
        for k in range(1, self.order + 1):
            by_ctx, d = self.levels[k]
            if k == 1:
                row = by_ctx[()]
                total = sum(row.values())
                gamma = sum(d[min(a, 3)] for a in row.values()) / total
                a = row.get(w, 0)
                p = (a - d[min(a, 3)] if a else 0.0) / total + gamma / self.vocab
                continue
            if len(history) < k - 1:
                break
            ctx = history[len(history) - (k - 1):]
            row = by_ctx.get(ctx)
            if not row:
                continue
            total = sum(row.values())
            gamma = sum(d[min(a, 3)] for a in row.values()) / total
            a = row.get(w, 0)
            p = (a - d[min(a, 3)] if a else 0.0) / total + gamma * p
        return p


def _random_chunks(seed, n_chunks=40, length=60, vocab=9):
    rng = np.random.default_rng(seed)
    # a skewed distribution with some structure so that higher orders are informative
    p = np.arange(vocab, 0, -1, dtype=float)
    p /= p.sum()
    x = rng.choice(vocab, size=(n_chunks, length), p=p)
    x[:, 1::3] = (x[:, 0::3][:, : x[:, 1::3].shape[1]] + 1) % vocab
    return x.astype(np.int32)


# ---------------------------------------------------------------- hand-checked cases
def test_unigram_is_add_one_relative_frequency():
    m = KNModel.build(np.array([[0, 1, 0, 1, 0, 2]], dtype=np.int32), 1, 4)
    assert m.unigram == pytest.approx([(3 + 1) / 10, (2 + 1) / 10, (1 + 1) / 10, (0 + 1) / 10])
    assert m.unigram.sum() == pytest.approx(1.0)
    lp = m.log_probs(np.zeros((2, 0), dtype=int), np.array([0, 3]))
    assert lp == pytest.approx([math.log(0.4), math.log(0.1)])


def test_bigram_by_hand():
    # bigrams in the chunk: (0,1) x2, (0,2) x1, (1,0) x2.  n1 = 1, n2 = 2, n3 = n4 = 0, so the
    # count-of-counts estimate is unavailable and the discount is n1 / (n1 + 2 n2) = 0.2.
    # context 0: total 3, backoff weight (0.2 + 0.2) / 3;  context 1: total 2, backoff weight 0.2 / 2.
    # unigram level: each word has one distinct left neighbour -> uniform 1/3.
    m = KNModel.build(np.array([[0, 1, 0, 1, 0, 2]], dtype=np.int32), 2, 3)
    assert m.unigram == pytest.approx([1 / 3] * 3)
    p = np.exp(m.log_probs(np.array([[0], [0], [0], [1], [1], [1]]), np.array([0, 1, 2, 0, 1, 2])))
    g0 = 0.4 / 3
    assert p == pytest.approx([g0 / 3, 1.8 / 3 + g0 / 3, 0.8 / 3 + g0 / 3, 1.8 / 2 + 0.1 / 3, 0.1 / 3, 0.1 / 3])
    assert p[:3].sum() == pytest.approx(1.0) and p[3:].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- properties
@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_matches_reference_and_sums_to_one(order, wide):
    vocab = 9
    chunks = _random_chunks(order)
    m = KNModel.build(chunks, order, vocab, wide=wide)
    ref = RefKN(chunks.tolist(), order, vocab)
    rng = np.random.default_rng(100 + order)
    seen = [tuple(chunks[i, j:j + order - 1]) for i, j in zip(rng.integers(0, len(chunks), 25), rng.integers(0, 40, 25))]
    unseen = [tuple(rng.integers(0, vocab, order - 1)) for _ in range(25)]
    for hist in seen + unseen:
        h = np.tile(np.array(hist), (vocab, 1))
        p = np.exp(m.log_probs(h, np.arange(vocab)))
        assert p.sum() == pytest.approx(1.0, abs=1e-9)
        assert p == pytest.approx([ref.prob(hist, w) for w in range(vocab)], rel=1e-6, abs=1e-12)


@pytest.mark.parametrize("order", [2, 3, 5])
def test_both_sorts_of_the_top_level_give_the_same_model(order):
    # With the real 50k vocabulary a 5-gram does not fit in one int64 and is sorted on (first token, rest);
    # smaller cases are sorted as one key. Force each way and compare every array of the model.
    from evaluation.ngram_kn import _unique_wide
    vocab = 13
    rng = np.random.default_rng(order)
    chunks = rng.integers(0, vocab, size=(50, 40)).astype(np.int32)
    chunks[:, ::2] = chunks[:, ::2] % 3                      # repeats, so counts above 1 exist
    a, b = KNModel.build(chunks, order, vocab, wide=False), KNModel.build(chunks, order, vocab, wide=True)
    assert np.array_equal(a.unigram, b.unigram)
    for la, lb in zip(a.levels, b.levels):
        for name in ("ctx_keys", "ctx_total", "ctx_gamma", "ent_keys", "ent_count", "discounts"):
            assert np.array_equal(getattr(la, name), getattr(lb, name)), name
    # and the distinct k-grams themselves against a plain Counter
    ctx, w, n = _unique_wide(chunks, order, vocab)
    want = Counter(tuple(ch[i:i + order]) for ch in chunks.tolist() for i in range(len(ch) - order + 1))
    got = {}
    for c, x, k in zip(ctx.tolist(), w.tolist(), n.tolist()):
        digits = []
        for _ in range(order - 1):
            digits.append(c % vocab)
            c //= vocab
        got[tuple(reversed(digits)) + (x,)] = k
    assert got == dict(want)
    keys = [tuple(k) for k in got]
    assert keys == sorted(keys)                              # sorted by context, then word


def test_short_or_unseen_history_backs_off():
    vocab = 9
    chunks = _random_chunks(7)
    m3, m5 = KNModel.build(chunks, 3, vocab), KNModel.build(chunks, 5, vocab)
    ref = RefKN(chunks.tolist(), 5, vocab)
    w = np.arange(vocab)
    # one token of history under a 5-gram model: the order-2 level of that model
    h = np.tile(np.array([-1, -1, -1, 4]), (vocab, 1))
    assert np.exp(m5.log_probs(h, w)) == pytest.approx([ref.prob((4,), x) for x in w], rel=1e-6)
    # no history at all: the model's unigram level
    assert np.exp(m5.log_probs(np.full((vocab, 4), -1), w)) == pytest.approx(m5.unigram)
    # an id that never occurs in training (the cache's BOS) behaves like missing history
    hb = np.tile(np.array([-1, -1, vocab + 5, 4]), (vocab, 1))
    assert m5.log_probs(hb, w) == pytest.approx(m5.log_probs(h, w))
    assert np.exp(m3.log_probs(np.tile(np.array([-1, 4]), (vocab, 1)), w)).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_score_targets_matches_direct_computation(order):
    vocab = 9
    chunks = _random_chunks(11)
    m = KNModel.build(chunks, order, vocab)
    ref = RefKN(chunks.tolist(), order, vocab) if order > 1 else None
    rng = np.random.default_rng(5)
    seqs = [list(rng.integers(0, vocab, n)) for n in (1, 2, 4, 9, 17)] + [[vocab + 1] + list(rng.integers(0, vocab, 6))]
    ctx = [0, 1, 2, 5, 3, 1]
    got = m.score_targets(seqs, ctx)
    for seq, c, lp in zip(seqs, ctx, got):
        assert len(lp) == len(seq) - c
        direct = []
        for j in range(c, len(seq)):
            hist = [t for t in seq[max(0, j - (order - 1)):j]]
            if order == 1:
                direct.append(math.log(m.unigram[seq[j]]))
                continue
            # drop history from the last out-of-vocabulary token leftwards
            bad = [i for i, t in enumerate(hist) if not 0 <= t < vocab]
            hist = hist[bad[-1] + 1:] if bad else hist
            direct.append(math.log(ref.prob(hist, seq[j])))
        assert lp == pytest.approx(direct, rel=1e-6)
        if len(lp):
            assert float(np.mean(lp)) == pytest.approx(sum(direct) / len(direct), rel=1e-6)


def test_ngrams_do_not_cross_chunks():
    a = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int32)
    m = KNModel.build(a, 2, 8)
    # (3, 4) spans the chunk boundary and must be unseen: p(4 | 3) is pure backoff
    assert not (m.levels[0].ctx_keys == 3).any()
    assert math.exp(m.log_probs(np.array([[3]]), np.array([4]))[0]) == pytest.approx(m.unigram[4])


def test_save_load_roundtrip(tmp_path):
    chunks = _random_chunks(3)
    m = KNModel.build(chunks, 4, 9)
    m2 = KNModel.load(m.save(tmp_path / "m.npz"))
    h = np.array(list(itertools.product(range(3), repeat=3)))
    w = np.arange(len(h)) % 9
    assert m2.log_probs(h, w) == pytest.approx(m.log_probs(h, w))
    assert (m2.order, m2.vocab_size, m2.n_tokens) == (4, 9, chunks.size)


# ---------------------------------------------------------------- the eval_v2-shaped scorer (scripts/ngram_cell.py)
def _load_cell_script():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "ngram_cell.py"
    spec = importlib.util.spec_from_file_location("ngram_cell", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_score_benchmark_items_pairs_and_slor():
    from types import SimpleNamespace
    cell = _load_cell_script()
    vocab, order, bos = 9, 3, 50
    chunks = _random_chunks(21)
    m = KNModel.build(chunks, order, vocab)
    ref = RefKN(chunks.tolist(), order, vocab)
    uni = cell.unigram_log_probs(chunks.reshape(-1), vocab)
    counts = np.bincount(chunks.reshape(-1), minlength=vocab)
    assert uni == pytest.approx(np.log((counts + 1) / (chunks.size + vocab)), rel=1e-5)

    def row(item, status, context, target):
        full = [bos] + context + target                      # the stimulus cache prepends BOS to the context
        return SimpleNamespace(item_id=item, category="subject_drop", condition="c", pronoun_status=status, language="en",
                               full_token_ids=full, context_len=1 + len(context), full_len=len(full),
                               hotspot_token_index=1 + len(context))
    rows = [row(1, 1, [3, 4], [0, 1, 2]), row(1, 0, [3, 4], [1, 2]),      # overt / null versions of one item
            row(2, 1, [], [5, 0, 7, 1]), row(2, 0, [], [0, 7, 1])]        # no context: the first target follows BOS only
    items, pairs = cell.score_benchmark(m, SimpleNamespace(rows=rows), uni, "ngram_3-en-baseline-h0-s0", "ngram_3",
                                        "baseline", 0, 7, "label")
    assert len(items) == 4 and len(pairs) == 2
    for e, it in zip(rows, items):
        direct = []
        for j in range(e.context_len, e.full_len):
            hist = [t for t in e.full_token_ids[max(0, j - (order - 1)):j] if t != bos]   # BOS can only be leftmost here
            direct.append(math.log(ref.prob(hist, e.full_token_ids[j])))
        assert it.target_n_tokens == len(direct)
        assert it.per_token_log_prob == pytest.approx(direct, rel=1e-6)
        assert it.target_mean_log_prob == pytest.approx(sum(direct) / len(direct), rel=1e-6)
        assert it.target_sum_log_prob == pytest.approx(sum(direct), rel=1e-6)
        assert it.hotspot_log_prob == pytest.approx(direct[0], rel=1e-6)
        u = sum(float(uni[t]) for t in e.full_token_ids[e.context_len:])
        assert it.target_unigram_sum_log_prob == pytest.approx(u, rel=1e-6)
        assert it.slor == pytest.approx((sum(direct) - u) / len(direct), rel=1e-5)
        assert (it.checkpoint_step, it.architecture, it.intervention, it.rep) == (7, "ngram_3", "baseline", 0)
    for p in pairs:
        overt = next(i for i in items if i.item_id == p.item_id and i.pronoun_status == 1)
        null = next(i for i in items if i.item_id == p.item_id and i.pronoun_status == 0)
        assert p.prefers_overt_meanlp == (overt.target_mean_log_prob > null.target_mean_log_prob)
        assert p.log_prob_diff_overt_minus_null == pytest.approx(overt.target_mean_log_prob - null.target_mean_log_prob)
        assert p.prefers_overt_slor == (overt.slor > null.slor)


def test_corpus_dir_is_the_trainers(tmp_path):
    cell = _load_cell_script()
    composed = tmp_path / "manipulations" / "en" / "baseline"
    raw = tmp_path / "raw" / "en" / "train_90M"
    with pytest.raises(SystemExit):                       # nothing composed and raw not allowed
        cell.resolve_corpus_dir(tmp_path, "en", "baseline")
    assert cell.resolve_corpus_dir(tmp_path, "en", "baseline", allow_raw_baseline=True) == raw
    with pytest.raises(SystemExit):                       # the raw corpus never stands in for an intervention
        cell.resolve_corpus_dir(tmp_path, "en", "impoverish_case", allow_raw_baseline=True)
    composed.mkdir(parents=True)
    (composed / "COMPOSE_MANIFEST.json").write_text("{}")
    assert cell.resolve_corpus_dir(tmp_path, "en", "baseline", allow_raw_baseline=True) == composed
    assert cell.resolve_corpus_dir(tmp_path, "en", "baseline", corpus_dir=str(raw)) == raw


def test_trainer_cache_lookup_and_comparison(tmp_path):
    import json
    datasets = pytest.importorskip("datasets")
    cell = _load_cell_script()
    chunks = _random_chunks(4, n_chunks=30, length=20)
    data_root = tmp_path / "data"
    corpus = data_root / "manipulations" / "en" / "pdrop2_rand50_base"
    corpus.mkdir(parents=True)
    # the trainer keys its cache on the path it sees the corpus at, /opt/repo/data/...
    key = cell.trainer_cache_key("/opt/repo/data/manipulations/en/pdrop2_rand50_base", "C", "T", 20)
    wrong_tok = cell.trainer_cache_key("/opt/repo/data/manipulations/en/pdrop2_rand50_base", "C", "other", 20)
    for name, meta in [(key, {"corpus_content_hash": "C", "tokenizer_hash": "T", "max_sequence_length": 20, "manipulation": []}),
                       (wrong_tok, {"corpus_content_hash": "C", "tokenizer_hash": "other", "max_sequence_length": 20,
                                    "manipulation": []})]:
        datasets.Dataset.from_dict({"input_ids": chunks.tolist()}).save_to_disk(str(data_root / "chunked" / name), num_shards=3)
        (data_root / "chunked" / name / "meta.json").write_text(json.dumps(meta))
    found = cell.find_trainer_cache(data_root, corpus, "C", "T", 20)
    assert found is not None and found.name == key
    assert cell.find_trainer_cache(data_root, corpus, "C", "T", 1000) is None                # other chunk length
    assert cell.find_trainer_cache(data_root, corpus, "another corpus", "T", 20) is None
    assert cell.find_trainer_cache(data_root, data_root / "manipulations" / "en" / "baseline", "C", "T", 20) is None
    # a cache whose meta names other content is not accepted even at the right key
    (data_root / "chunked" / key / "meta.json").write_text(json.dumps(
        {"corpus_content_hash": "stale", "tokenizer_hash": "T", "max_sequence_length": 20, "manipulation": []}))
    assert cell.find_trainer_cache(data_root, corpus, "C", "T", 20) is None
    assert cell.same_as_trainer_cache(chunks, found)
    changed = chunks.copy()
    changed[17, 3] = (changed[17, 3] + 1) % 9
    assert not cell.same_as_trainer_cache(changed, found)
    assert not cell.same_as_trainer_cache(chunks[:-1], found)
    loaded = cell.load_trainer_chunks(found, 20)
    assert loaded.dtype == np.int32 and np.array_equal(loaded, chunks)
    with pytest.raises(SystemExit):
        cell.load_trainer_chunks(found, 7)


def test_trainer_cache_key_is_the_trainers(tmp_path):
    # the key is recomputed from hashes here; it has to stay equal to model_foundry.cache_keys.compute_cache_key
    from model_foundry.cache_keys import _corpus_content_hash, compute_cache_key
    cell = _load_cell_script()
    corpus, tok = tmp_path / "corpus", tmp_path / "tok"
    corpus.mkdir()
    tok.mkdir()
    (corpus / "a.train").write_text("one line\nanother line\n")
    (tok / "tokenizer.model").write_bytes(b"not a real model")
    want = compute_cache_key(str(corpus), str(tok), 1000, [])
    got = cell.trainer_cache_key(str(corpus), _corpus_content_hash(str(corpus)), cell.sha256_file(tok / "tokenizer.model"), 1000)
    assert got == want


def test_stimulus_rendering_and_benchmarks(tmp_path):
    cell = _load_cell_script()
    import ngram_benchmarks as nb                      # scripts/ is on the path once the cell script is loaded
    assert nb.stimulus_condition("baseline") == "baseline"
    assert nb.stimulus_condition("pdrop2_rand50_base") == "baseline"
    assert nb.stimulus_condition("pdrop2_robbianti99_base") == "baseline"
    assert nb.stimulus_condition("pdrop2_all100_base") == "baseline"
    assert nb.stimulus_condition("pdrop2_robbi30_enrichvm") == "enrich_verbal_morphology"
    assert nb.stimulus_condition("impoverish_case") == "impoverish_case"
    assert len(nb.STUDY2_BASE) == 55 and len(set(nb.STUDY2_BASE)) == 55
    assert {"pdrop2_rand10_base", "pdrop2_robbi95_base", "pdrop2_robbianti99_base", "pdrop2_all100_base"} <= set(nb.STUDY2_BASE)
    base = [k for k, _ in nb.benchmarks_for("en", "baseline")]
    assert [k for k, _ in nb.benchmarks_for("en", "pdrop2_rand50_base")] == base
    assert {"null_subj_v2_condition_matched_v1", "null_subj_test10m_robbi_v1", "null_subj_test10m_rater_base_s18500_v1",
            "null_subj_test10m_verbpos_v1"} <= set(base)
    assert [k for k, _ in nb.benchmarks_for("en", "enrich_verbal_morphology")] == [
        "null_subj_v2_condition_matched_v2", "null_subj_test10m_rater_enrichvm_v1"]          # the fixed items only
    assert [k for k, _ in nb.benchmarks_for("en", "impoverish_case")] == [
        "null_subj_v2_condition_matched_v1", "null_subj_test10m_rater_impcase_s21501_v1"]
    # every listed root holds the rendering its cells need
    repo = Path(__file__).resolve().parents[2]
    for cond in ["baseline", "pdrop2_rand50_base"] + nb.STUDY1:
        for _, root in nb.benchmarks_for("en", cond):
            assert list((repo / root / nb.stimulus_condition(cond) / "en").glob("*.csv")), (cond, root)

    class FakeEval:                                     # stands in for scripts/eval_v2_cell.py
        @staticmethod
        def _validate_matched_stimuli(root, expected):
            return {"conditions": {}}, "sha"
    root = tmp_path / "stim"
    for rendering in ("baseline", "impoverish_case"):
        (root / rendering / "en").mkdir(parents=True)
        (root / rendering / "en" / "x.csv").write_text("a\n")
    (root / "manifest.json").write_text("{}")
    paths, _, _ = cell.resolve_stimuli(root, "pdrop2_robbi70_base", "en", FakeEval)
    assert paths[0].parent == root / "baseline" / "en"
    paths, _, _ = cell.resolve_stimuli(root, "impoverish_case", "en", FakeEval)
    assert paths[0].parent == root / "impoverish_case" / "en"
    with pytest.raises(SystemExit):                     # no rendering for this intervention: not the baseline items
        cell.resolve_stimuli(root, "lemmatize_verbs", "en", FakeEval)


def test_cells_already_on_s3_are_recognised():
    botocore = pytest.importorskip("botocore")
    from botocore.exceptions import ClientError
    cell = _load_cell_script()

    class FakeS3:
        def __init__(self, keys, broken=False):
            self.keys, self.broken, self.asked = set(keys), broken, []

        def head_object(self, Bucket, Key):
            self.asked.append(Key)
            if self.broken:
                raise ClientError({"Error": {"Code": "500"}}, "HeadObject")
            if Key not in self.keys:
                raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
            return {}

    name = "ngram_3-en-pdrop2_rand50_base-h0-s0"
    every = [f"eval_results/{b}/{t}/cell_id={name}.parquet" for b in ("bench_a", "bench_b") for t in cell.TABLES]
    assert cell.tables_on_s3(FakeS3(every), "bucket", ["bench_a", "bench_b"], name)
    assert not cell.tables_on_s3(FakeS3(every[:-1]), "bucket", ["bench_a", "bench_b"], name)      # one table missing
    assert not cell.tables_on_s3(FakeS3([]), "bucket", ["bench_a"], name)
    with pytest.raises(ClientError):                    # an S3 fault is not "missing"
        cell.tables_on_s3(FakeS3(every, broken=True), "bucket", ["bench_a"], name)
