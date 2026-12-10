#!/usr/bin/env python3
"""Real subject sites from held-out Spanish text, as minimal pairs.

Two kinds of line-initial site, first and second person only (the verb ending
says which pronoun belongs there):

  attested overt  the writer wrote the pronoun ("Yo creo que ...");
                  the pair is the line as written and the line without it
  attested null   the writer dropped it ("Creo que ...");
                  the pair is the line as written and the line with the pronoun added

Every pair is (with pronoun, without pronoun), so the two kinds score the same
way and the headline is the difference between them: does the model want the
pronoun more where a writer used one? Sites are matched on person and verb
lemma, so the comparison is between the same verbs.

Lines are single lines with no context. The Spanish training text is shuffled
line by line, so a preceding line would be unrelated to it anyway.

Filters (all conservative; the rejects are counted in the log):
  * 5 to 25 words, no question marks, not a Gutenberg line (those are wrapped fragments);
  * the line starts with [pronoun] [no] [clitics] finite verb, indicative, person 1 or 2;
  * 1sg: present, preterite or future only (the imperfect and conditional share a form with 3sg);
  * 2sg: form ends in -s or -ste (rules out imperatives); 1pl: ends in -mos, and not "vamos";
  * attested null: the verb has no subject of its own; attested overt: the pronoun is that verb's subject;
  * neither member of the pair occurs verbatim in the training text.

    python scripts/sample_es_natural_sites.py --heldout <dir with *.test> \
        --train data/spanish/train_90M --out evaluation/stimuli/null-subj-es-v2/natural
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PRONOUN = {("1", "Sing"): "yo", ("2", "Sing"): "tú", ("1", "Plur"): "nosotros"}
CELL = {("1", "Sing"): "1sg", ("2", "Sing"): "2sg", ("1", "Plur"): "1pl"}
OVERT_FORMS = {"yo": ("1", "Sing"), "tú": ("2", "Sing"), "nosotros": ("1", "Plur"), "nosotras": ("1", "Plur")}
CLITICS = {"me", "te", "se", "lo", "la", "los", "las", "le", "les", "nos", "os"}
IRREGULAR_1SG = {"sé", "he", "voy", "doy", "soy", "estoy", "fui", "dije", "hice", "tuve", "pude", "puse",
                 "quise", "vine", "supe", "estuve", "traje", "di", "vi", "anduve", "conduje", "cupe"}
SKIP_SOURCES = {"gutenberg"}
COLUMNS = ["item_id", "category", "condition", "pronoun_status", "context", "target",
           "hotspot_token", "hotspot_position", "language", "names", "generator"]
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def h(line: str) -> int:
    return int.from_bytes(hashlib.blake2b(line.encode("utf-8"), digest_size=8).digest(), "big")


def form_ok(form: str, person: str, number: str, morph) -> bool:
    f = form.lower()
    if "Ind" not in morph.get("Mood") or "Fin" not in morph.get("VerbForm"):
        return False
    if (person, number) == ("2", "Sing"):
        return f.endswith("s") or f.endswith("ste")
    if (person, number) == ("1", "Plur"):
        return f.endswith("mos") and f != "vamos"
    if (person, number) == ("1", "Sing"):
        if not set(morph.get("Tense")) & {"Pres", "Past", "Fut"}:
            return False
        if f.endswith(("aba", "ía", "ría")):
            return False
        return f.endswith(("o", "é", "í", "oy")) or f in IRREGULAR_1SG
    return False


def find_site(doc):
    """Return (kind, person, number, verb_index, pronoun_index or None) for a line-initial site, else a reject reason."""
    toks = [t for t in doc if not t.is_space]
    if not toks or not toks[0].text[:1].isalpha():
        return "starts with punctuation"
    i = 0
    pron = None
    if toks[0].lower_ in OVERT_FORMS:
        pron = toks[0]
        i = 1
    if i < len(toks) and toks[i].lower_ == "no":
        i += 1
    while i < len(toks) and toks[i].lower_ in CLITICS and toks[i].pos_ in ("PRON", "DET"):
        i += 1
    if i >= len(toks) - 2:
        return "too short after the verb group"
    verb = toks[i]
    if verb.pos_ not in ("VERB", "AUX"):
        return "no verb after the verb group"
    if toks[i + 1].text in {",", ".", "...", "…"}:
        return "verb followed by punctuation"
    person = "".join(verb.morph.get("Person"))
    number = "".join(verb.morph.get("Number"))
    if (person, number) not in PRONOUN:
        return "verb is not 1sg, 2sg or 1pl"
    if not form_ok(verb.text, person, number, verb.morph):
        return "verb form filtered"
    # the lexical verb carries the subject when `verb` is an auxiliary
    head = verb.head if verb.dep_ in ("aux", "cop") else verb
    subjects = [c for c in list(head.children) + list(verb.children) if c.dep_ in ("nsubj", "csubj")]
    if pron is not None:
        if OVERT_FORMS[pron.lower_] != (person, number):
            return "pronoun and verb disagree"
        if pron.dep_ != "nsubj" or pron.head.i not in (head.i, verb.i):
            return "pronoun is not the verb's subject"
        if any(c.i != pron.i for c in subjects):
            return "second subject"
        if any(c.dep_ in ("conj", "appos", "acl", "amod", "nmod") for c in pron.children):
            return "modified or coordinated pronoun"
        return ("overt", person, number, i, 0)
    if subjects:
        return "null site has an overt subject"
    return ("null", person, number, i, None)


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def low(s: str) -> str:
    return s[:1].lower() + s[1:]


def make_pair(line: str, doc, site):
    kind, person, number, vi, _ = site
    toks = [t for t in doc if not t.is_space]
    verb = toks[vi]
    upper = line[:1].isupper()   # CHILDES utterances are lowercase throughout; keep each line's own convention
    if kind == "overt":
        rest = line[toks[1].idx:]
        with_p, without_p = line, (cap(rest) if upper else rest)
    else:
        first = toks[0]
        keep_case = first.pos_ == "PROPN"
        body = line[first.idx:]
        pron = PRONOUN[(person, number)]
        with_p = (cap(pron) if upper else pron) + " " + (body if keep_case or not upper else low(body))
        without_p = line
    # hotspot position: whitespace-token index of the verb in each member
    def pos_of(text):
        words = text.split()
        for j, w in enumerate(words):
            if WORD.findall(w.lower())[:1] == [verb.lower_]:
                return j, w
        return None, None
    p1, w1 = pos_of(with_p)
    p0, w0 = pos_of(without_p)
    if p1 is None or p0 is None:
        return None
    return with_p, without_p, (w1, p1), (w0, p0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout", required=True, type=Path)
    ap.add_argument("--train", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-cell", type=int, default=200, help="pairs per person and kind")
    ap.add_argument("--per-lemma", type=int, default=12, help="cap per verb lemma, per person and kind")
    ap.add_argument("--max-lines-per-source", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--n-process", type=int, default=4)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    import spacy
    nlp = spacy.load("es_core_news_lg", disable=["ner"])

    print("hashing training lines ...", flush=True)
    seen = set()
    for path in sorted(args.train.glob("*.train")):
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                seen.add(h(line.strip()))
    print(f"  {len(seen):,} distinct training lines", flush=True)

    cands = []
    for path in sorted(args.heldout.glob("*.test")):
        source = path.stem
        if source in SKIP_SOURCES:
            continue
        lines = []
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = " ".join(line.split())
                n = len(line.split())
                if 5 <= n <= 25 and "?" not in line and "¿" not in line and line[:1].isalpha():
                    lines.append(line)
        lines = sorted(set(lines))
        rng.shuffle(lines)
        cands += [(source, l) for l in lines[: args.max_lines_per_source]]
    print(f"{len(cands):,} candidate lines", flush=True)

    rejects = Counter()
    sites = defaultdict(list)   # (kind, cell) -> [dict]
    docs = nlp.pipe((l for _, l in cands), batch_size=1000, n_process=args.n_process)
    for (source, line), doc in zip(cands, docs):
        site = find_site(doc)
        if isinstance(site, str):
            rejects[site] += 1
            continue
        pair = make_pair(line, doc, site)
        if pair is None:
            rejects["could not locate the verb in the pair"] += 1
            continue
        with_p, without_p, hs1, hs0 = pair
        if h(with_p) in seen or h(without_p) in seen:
            rejects["a member occurs verbatim in training"] += 1
            continue
        kind, person, number, vi, _ = site
        toks = [t for t in doc if not t.is_space]
        sites[(kind, CELL[(person, number)])].append(dict(
            source=source, lemma=toks[vi].lemma_.lower(), verb=toks[vi].lower_, with_p=with_p,
            without_p=without_p, hs1=hs1, hs0=hs0, n_words=len(line.split())))
    print("sites found:", {f"{k[0]}_{k[1]}": len(v) for k, v in sorted(sites.items())}, flush=True)

    # match overt and null sites on verb lemma within person
    rows, key = [], []
    for cell in ("1sg", "2sg", "1pl"):
        by_lemma = {kind: defaultdict(list) for kind in ("overt", "null")}
        for kind in ("overt", "null"):
            pool = sites[(kind, cell)]
            rng.shuffle(pool)
            for s in pool:
                by_lemma[kind][s["lemma"]].append(s)
        lemmas = sorted(set(by_lemma["overt"]) & set(by_lemma["null"]))
        quota = {l: min(len(by_lemma["overt"][l]), len(by_lemma["null"][l]), args.per_lemma) for l in lemmas}
        total = sum(quota.values())
        if total > args.per_cell:   # trim the largest lemmas first, deterministically
            order = sorted(lemmas, key=lambda l: (-quota[l], l))
            while total > args.per_cell:
                for l in order:
                    if total > args.per_cell and quota[l] > 1:
                        quota[l] -= 1
                        total -= 1
        for kind in ("overt", "null"):
            picked = [s for l in lemmas for s in by_lemma[kind][l][: quota[l]]]
            picked.sort(key=lambda s: (s["lemma"], s["with_p"]))
            for n, s in enumerate(picked, 1):
                cond = f"nat_{kind}_{cell}"
                for status, text, (tok, pos) in (("1", s["with_p"], s["hs1"]), ("0", s["without_p"], s["hs0"])):
                    rows.append(dict(item_id=n, category="natural_subject", condition=cond, pronoun_status=status,
                                     context="", target=text, hotspot_token=tok, hotspot_position=pos,
                                     language="es", names="", generator=f"heldout:{s['source']}"))
                key.append(dict(category="natural_subject", condition=cond, item_id=n, source=s["source"],
                                lemma=s["lemma"], verb=s["verb"], attested=kind, n_words=s["n_words"],
                                with_word=s["with_p"], without_word=s["without_p"]))
        print(f"{cell}: {len(lemmas)} shared lemmas, {total} pairs per kind", flush=True)

    out = args.out / "es"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "natural_subject.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (args.out / "natural_item_key.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(key)
    with (args.out / "sampling_log.txt").open("w", encoding="utf-8") as fh:
        fh.write(f"seed {args.seed}; candidates {len(cands)}; per-cell {args.per_cell}; per-lemma {args.per_lemma}\n")
        fh.write("sites found: " + repr({f"{k[0]}_{k[1]}": len(v) for k, v in sorted(sites.items())}) + "\n")
        for reason, n in rejects.most_common():
            fh.write(f"reject\t{n}\t{reason}\n")
    print(f"wrote {len(rows) // 2} pairs")
    for reason, n in rejects.most_common(8):
        print(f"  reject {n:7d}  {reason}")


if __name__ == "__main__":
    main()
