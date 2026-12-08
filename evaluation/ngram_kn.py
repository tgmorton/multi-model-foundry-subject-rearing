"""N-gram baseline language models: interpolated modified Kneser-Ney, orders 1-5.

The neural learners in this study see the corpus as one token stream cut into fixed-length chunks
(model_foundry/data.py: lines concatenated with no separator, a chunk every ``max_sequence_length``
tokens, no BOS/EOS). The n-gram models here are estimated from the same chunks:

- an n-gram is counted when all of its tokens lie inside one chunk (a neural model never conditions
  across a chunk boundary either), so n-grams do cross line and sentence boundaries;
- no boundary symbols are added in training;
- at scoring time a token is conditioned on the n-1 tokens before it. When fewer are available, or the
  history holds a token never seen in training (the BOS the evaluation cache prepends), the model backs
  off to the longest history it has, which for an unseen context is what Kneser-Ney backoff gives anyway.

Estimator (Chen & Goodman 1999, the one KenLM's ``lmplz`` implements): for the highest order the counts
are corpus counts; for every lower order they are continuation counts (number of distinct words seen to
the left). Three discounts per order from the count-of-counts,

    Y = n1 / (n1 + 2 n2),  D1 = 1 - 2 Y n2 / n1,  D2 = 2 - 3 Y n3 / n2,  D3+ = 3 - 4 Y n4 / n3,

    p_k(w | c) = max(a(c, w) - D(a), 0) / a(c) + gamma(c) * p_{k-1}(w | c'),
    gamma(c)   = (D1 N1(c) + D2 N2(c) + D3+ N3+(c)) / a(c),

with the unigram level interpolated with the uniform distribution over the vocabulary. The order-1
model is not Kneser-Ney: it is the plain unigram relative frequency with add-one smoothing, so pieces
absent from the training sample still get a finite score.

Everything is numpy on sorted integer keys (a context of up to four tokens is one int64 in base V), so a
5-gram model of a 128M-token corpus is built with a handful of sorts (about a minute and a half) and queried
with binary searches. Nothing is pruned or quantised.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

MAX_ORDER = 5


def _context_keys(chunks: np.ndarray, k: int, base: int) -> Tuple[np.ndarray, np.ndarray]:
    """All k-grams that lie inside a chunk: (key of the first k-1 tokens, last token)."""
    n_chunks, length = chunks.shape
    width = length - k + 1
    if width <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int32)
    ctx = np.zeros(n_chunks * width, dtype=np.int64)
    for i in range(k - 1):
        ctx *= base
        ctx += chunks[:, i:i + width].reshape(-1)
    return ctx, np.ascontiguousarray(chunks[:, k - 1:]).reshape(-1).astype(np.int32, copy=False)


def _unique_pairs(ctx: np.ndarray, w: np.ndarray, base: int, clobber: bool = False
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct (ctx, w) pairs sorted by ctx then w, and how many rows each has.

    The pair is sorted as the single key ctx * base + w, which must fit in an int64 (the caller checks).
    With ``clobber`` the key is built in ``ctx``'s own memory.
    """
    if len(ctx) == 0:
        return ctx, w, np.zeros(0, np.int64)
    key = ctx if clobber else ctx.copy()
    key *= base
    key += w
    key.sort()
    new = np.empty(len(key), dtype=bool)
    new[0] = True
    np.not_equal(key[1:], key[:-1], out=new[1:])
    starts = np.flatnonzero(new)
    del new
    counts = np.diff(starts, append=len(key))
    key = key[starts]
    w_out = (key % base).astype(np.int32)
    key //= base
    return key, w_out, counts


def _unique_wide(chunks: np.ndarray, k: int, base: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Distinct k-grams as (context key, word, count) when context and word do not fit in one int64
    (order 5 with a 50k vocabulary: 50004 ** 5 > 2 ** 63).

    The k-gram is sorted on (first token, the other k-1 tokens as one int64): a radix pass over the first
    token, then every first-token bucket sorted in place. Same result as a two-key sort on (context, word),
    about thirty times faster, and it never holds more than three arrays as long as the corpus.
    """
    n_chunks, length = chunks.shape
    width = length - k + 1
    if width <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), np.zeros(0, np.int64)
    if base > 2 ** 16:
        raise ValueError("vocabulary too large for the 16-bit radix pass")
    first = np.ascontiguousarray(chunks[:, :width]).reshape(-1)
    rest = np.zeros(n_chunks * width, dtype=np.int64)
    for i in range(1, k):
        rest *= base
        rest += chunks[:, i:i + width].reshape(-1)
    per_first = np.bincount(first, minlength=base)
    order = np.argsort(first.astype(np.uint16), kind="stable")      # numpy sorts 16-bit integers by radix
    del first
    rest = rest[order]
    del order
    bounds = np.concatenate(([0], np.cumsum(per_first)))
    for t in np.flatnonzero(per_first > 1):
        rest[bounds[t]:bounds[t + 1]].sort()
    new = np.empty(len(rest), dtype=bool)
    new[0] = True
    np.not_equal(rest[1:], rest[:-1], out=new[1:])
    new[bounds[:-1][per_first > 0]] = True                          # a new first token starts a new k-gram
    starts = np.flatnonzero(new)
    del new
    counts = np.diff(starts, append=len(rest))
    rest = rest[starts]
    ctx = np.searchsorted(bounds, starts, side="right") - 1         # the first token of each distinct k-gram
    del starts
    ctx *= base ** (k - 2)
    w = (rest % base).astype(np.int32)
    rest //= base
    ctx += rest
    return ctx, w, counts


def _discounts(a: np.ndarray) -> np.ndarray:
    """D0 = 0, D1, D2, D3+ from the count-of-counts of the adjusted counts ``a``."""
    n = [int(np.count_nonzero(a == r)) for r in (1, 2, 3, 4)]
    d = np.zeros(4)
    if all(x > 0 for x in n):
        y = n[0] / (n[0] + 2.0 * n[1])
        d[1] = 1 - 2 * y * n[1] / n[0]
        d[2] = 2 - 3 * y * n[2] / n[1]
        d[3] = 3 - 4 * y * n[3] / n[2]
    if not all(x > 0 for x in n) or not all(0 < d[r] < r for r in (1, 2, 3)):
        # too little data for the count-of-counts estimate: one absolute discount
        d[1:] = n[0] / (n[0] + 2.0 * n[1]) if n[0] and n[1] else 0.75
    return d


@dataclass
class _Level:
    """One order of the model: discounted counts per (context, word) and the weight left for backoff."""
    ctx_keys: np.ndarray          # sorted distinct context keys
    ctx_total: np.ndarray         # sum of adjusted counts in the context
    ctx_gamma: np.ndarray         # backoff weight
    ent_keys: np.ndarray          # sorted: context index * base + word
    ent_count: np.ndarray         # adjusted count (the discount is applied at query time)
    discounts: np.ndarray


def _make_level(ctx: np.ndarray, w: np.ndarray, a: np.ndarray, base: int) -> _Level:
    d = _discounts(a)
    new = np.empty(len(ctx), dtype=bool)
    new[0] = True
    np.not_equal(ctx[1:], ctx[:-1], out=new[1:])
    starts = np.flatnonzero(new)
    total = np.add.reduceat(a, starts).astype(np.float64)
    n1 = np.add.reduceat(a == 1, starts, dtype=np.int64)
    n2 = np.add.reduceat(a == 2, starts, dtype=np.int64)
    n3 = np.add.reduceat(a >= 3, starts, dtype=np.int64)
    gamma = (d[1] * n1 + d[2] * n2 + d[3] * n3) / total
    ent = np.cumsum(new, dtype=np.int64)                  # context index + 1 of every entry
    del new
    ent -= 1
    ent *= base
    ent += w
    return _Level(ctx_keys=ctx[starts], ctx_total=total, ctx_gamma=gamma, ent_keys=ent,
                  ent_count=a.astype(np.int32), discounts=d)


@dataclass
class KNModel:
    order: int
    vocab_size: int
    n_tokens: int                                   # training tokens the counts come from
    unigram: np.ndarray                             # p(w) at the lowest level, length vocab_size
    levels: List[_Level] = field(default_factory=list)   # orders 2..order
    meta: Dict[str, object] = field(default_factory=dict)

    # ---- estimation
    @classmethod
    def build(cls, chunks: np.ndarray, order: int, vocab_size: int, wide: Optional[bool] = None) -> "KNModel":
        """chunks: int array (n_chunks, chunk_length) of token ids in [0, vocab_size).

        ``wide`` picks how the highest-order n-grams are sorted (see _unique_wide); the default decides
        from the vocabulary size and both ways give the same model.
        """
        if not 1 <= order <= MAX_ORDER:
            raise ValueError(f"order must be 1..{MAX_ORDER}")
        chunks = np.ascontiguousarray(chunks, dtype=np.int32)
        if chunks.ndim != 2:
            raise ValueError("chunks must be 2-dimensional")
        if chunks.size and (chunks.min() < 0 or chunks.max() >= vocab_size):
            raise ValueError("token id outside the vocabulary")
        base = int(vocab_size)
        if base ** (MAX_ORDER - 1) >= 2 ** 63:
            raise ValueError("vocabulary too large for int64 context keys")
        n_tokens = int(chunks.size)
        if order == 1:
            c = np.bincount(chunks.reshape(-1), minlength=vocab_size).astype(np.float64)
            return cls(1, vocab_size, n_tokens, (c + 1.0) / (c.sum() + vocab_size),
                       meta={"estimator": "unigram relative frequency, add-one"})
        if chunks.shape[1] < order or chunks.shape[0] == 0:
            raise ValueError("chunks are shorter than the order")
        pair_fits = base ** order < 2 ** 63                 # context and word together in one int64
        if wide is None:
            wide = not pair_fits
        if wide:
            uctx, uw, a = _unique_wide(chunks, order, base)
        elif pair_fits:
            ctx, w = _context_keys(chunks, order, base)
            uctx, uw, a = _unique_pairs(ctx, w, base, clobber=True)
            del ctx, w
        else:
            raise ValueError("wide=False needs vocab_size ** order < 2 ** 63")
        levels = [None] * (order - 1)
        types = {order: int(len(a))}
        for k in range(order, 1, -1):
            levels[k - 2] = _make_level(uctx, uw, a, base)
            del a
            # continuation counts for order k-1: distinct left neighbours of each (k-1)-gram.
            uctx %= base ** (k - 2)                         # drop the leftmost context token
            uctx, uw, a = _unique_pairs(uctx, uw, base, clobber=True)
            types[k - 1] = int(len(a))
        d = _discounts(a)
        disc = np.zeros(vocab_size)
        disc[uw] = a - d[np.minimum(a, 3)]
        total = float(a.sum())
        gamma = float((d[1] * np.count_nonzero(a == 1) + d[2] * np.count_nonzero(a == 2)
                       + d[3] * np.count_nonzero(a >= 3)) / total)
        unigram = disc / total + gamma / vocab_size
        return cls(order, vocab_size, n_tokens, unigram, levels,
                   meta={"estimator": "interpolated modified Kneser-Ney", "types": types,
                         "discounts": {k + 2: [float(x) for x in lv.discounts[1:]] for k, lv in enumerate(levels)}})

    # ---- scoring
    def log_probs(self, history: np.ndarray, words: np.ndarray) -> np.ndarray:
        """Natural-log p(word | history).

        history: int array (Q, order-1), the tokens before each word, most recent last, padded on the
        left with -1 where there is less history. words: int array (Q,).
        """
        words = np.asarray(words, dtype=np.int64)
        ok_w = (words >= 0) & (words < self.vocab_size)
        p = np.where(ok_w, self.unigram[np.where(ok_w, words, 0)], self.unigram.min())
        if self.order == 1:
            return np.log(p)
        history = np.asarray(history, dtype=np.int64).reshape(len(words), -1)
        if history.shape[1] < self.order - 1:
            pad = np.full((len(words), self.order - 1 - history.shape[1]), -1, dtype=np.int64)
            history = np.concatenate([pad, history], axis=1)
        base = self.vocab_size
        for k in range(2, self.order + 1):
            lv = self.levels[k - 2]
            h = history[:, history.shape[1] - (k - 1):]
            valid = ((h >= 0) & (h < base)).all(axis=1) & ok_w
            key = np.zeros(len(words), dtype=np.int64)
            for i in range(k - 1):
                key = key * base + np.where(valid, h[:, i], 0)
            ci = np.searchsorted(lv.ctx_keys, key)
            ci_c = np.minimum(ci, len(lv.ctx_keys) - 1)
            seen = valid & (lv.ctx_keys[ci_c] == key)
            ek = ci_c * base + np.where(ok_w, words, 0)
            ei = np.minimum(np.searchsorted(lv.ent_keys, ek), len(lv.ent_keys) - 1)
            a = np.where(seen & (lv.ent_keys[ei] == ek), lv.ent_count[ei], 0)
            disc = a - lv.discounts[np.minimum(a, 3)]
            p = np.where(seen, disc / lv.ctx_total[ci_c] + lv.ctx_gamma[ci_c] * p, p)
        return np.log(p)

    def score_targets(self, sequences: Sequence[Sequence[int]], context_lens: Sequence[int]) -> List[np.ndarray]:
        """Per sequence, the log-probability of every token from position ``context_len`` on, each
        conditioned on the tokens before it in the same sequence (context included)."""
        n = self.order
        hist, words, owner = [], [], []
        for s, (seq, c) in enumerate(zip(sequences, context_lens)):
            seq = np.asarray(seq, dtype=np.int64)
            if c >= len(seq):
                continue
            padded = np.concatenate([np.full(max(n - 1, 1), -1, dtype=np.int64), seq])
            pos = np.arange(c, len(seq))
            if n > 1:
                idx = pos[:, None] + np.arange(n - 1)[None, :] + (max(n - 1, 1) - (n - 1))
                hist.append(padded[idx])
            words.append(seq[pos])
            owner.append(np.full(len(pos), s))
        out: List[np.ndarray] = [np.zeros(0) for _ in sequences]
        if not words:
            return out
        w = np.concatenate(words)
        h = np.concatenate(hist) if n > 1 else np.zeros((len(w), 0), dtype=np.int64)
        lp = self.log_probs(h, w)
        o = np.concatenate(owner)
        cuts = np.flatnonzero(np.diff(o)) + 1
        for s, part in zip(o[np.concatenate([[0], cuts])], np.split(lp, cuts)):
            out[int(s)] = part
        return out

    # ---- persistence
    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"unigram": self.unigram, "header": np.array([self.order, self.vocab_size, self.n_tokens], dtype=np.int64)}
        for i, lv in enumerate(self.levels):
            for name in ("ctx_keys", "ctx_total", "ctx_gamma", "ent_keys", "ent_count", "discounts"):
                arrays[f"L{i}_{name}"] = getattr(lv, name)
        with open(path, "wb") as fh:
            np.savez(fh, **arrays)
        return path

    @classmethod
    def load(cls, path) -> "KNModel":
        z = np.load(path)
        order, vocab, n_tokens = (int(x) for x in z["header"])
        levels = [_Level(*(z[f"L{i}_{name}"] for name in ("ctx_keys", "ctx_total", "ctx_gamma", "ent_keys", "ent_count", "discounts")))
                  for i in range(order - 1)]
        return cls(order, vocab, n_tokens, z["unigram"], levels)

    def nbytes(self) -> int:
        return int(self.unigram.nbytes + sum(getattr(lv, n).nbytes for lv in self.levels
                                             for n in ("ctx_keys", "ctx_total", "ctx_gamma", "ent_keys", "ent_count")))
