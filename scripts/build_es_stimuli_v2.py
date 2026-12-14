#!/usr/bin/env python3
"""Build the constructed part of the Spanish stimuli, version 2.

Reads the previous version (`evaluation/stimuli/null-subj-v2/staging/es`, left
untouched) and the authored sources in `evaluation/stimuli/null-subj-es-v2/src`,
and writes two renderings of the same items:

    constructed/es/*.csv        lowercase, punctuation split off (the English convention)
    constructed_cased/es/*.csv  capitals and attached punctuation, as in the training text

What changes from the previous version:
  * 23 item repairs from the 2026-12-08 audit (`src/repairs.csv`);
  * the 20 third-person subject-drop items whose "pronoun" was a demonstrative
    are replaced by items about people (`src/subject_drop_replacements.tsv`);
  * `subject_drop_no_agreement` (root infinitives) is dropped;
  * new `antecedent` cells: gender agreement says whether the embedded subject
    is the matrix subject (no pronoun expected) or the object (pronoun expected);
  * new `subject_drop_ambiguous` cells: the same sentence with a verb form that
    is shared by first and third person singular (imperfect) or one that is not (preterite).

Also writes `item_key.csv` (one row per pair, both renderings, origin and what
is expected) and, with `--tokenizer`, checks both renderings for unknown pieces.

    uv run --with sentencepiece python scripts/build_es_stimuli_v2.py \
        --tokenizer ~/.cache/subject-drop/overnight/es_stimuli_audit/es_shared_unigram/tokenizer.model
"""
from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STAGING = REPO / "evaluation/stimuli/null-subj-v2/staging/es"
ROOT = REPO / "evaluation/stimuli/null-subj-es-v2"
SRC = ROOT / "src"
COLUMNS = [
    "item_id", "category", "condition", "pronoun_status", "context", "target",
    "hotspot_token", "hotspot_position", "language", "names", "generator",
]
GENERATOR_NEW = "claude-fable-5-2"
DROPPED_FILES = {"subject_drop_no_agreement.csv"}
PUNCT = set(".,;:?!¿¡")
CLITICS = {"no", "me", "te", "se", "lo", "la", "los", "las", "le", "les", "nos", "os"}

# Words written with a capital in running Spanish text. Names in the previous
# version's `names` column, the two pet names, and the names and places used in
# the new items. Checked against capitalisation rates in the training text.
PROPER = {
    "ana", "clara", "daniel", "david", "elena", "lucas", "lucía", "lucia", "marco", "mario", "marta",
    "maría", "óscar", "oscar", "pablo", "sara", "sofía", "sofia", "milo", "pepper",
    "pedro", "juan", "carlos", "luis", "miguel", "diego", "javier", "andrés", "jorge", "manuel", "sergio",
    "carmen", "laura", "isabel", "paula", "rosa",
    "madrid", "sevilla", "francia", "italia", "europa",
}

# What each cell expects, and whether it should be reported. `expected` names the
# member a Spanish speaker should prefer: "without" (status 0), "with" (status 1) or "none".
CELLS = {
    ("subject_drop", "*"): ("without", True, "Null subject is the default; the pronoun reads as contrast."),
    ("embedded_drop", "emb_coref"): ("without", True, "Embedded subject is the matrix subject."),
    ("embedded_drop", "emb_noncoref"): (
        "none", False,
        "Verb agreement already rules out the matrix subject, so no pronoun is needed. Superseded by the "
        "antecedent cells; kept for continuity, not interpreted."),
    ("control", "*"): ("without", True, "A pronoun inside a control clause is ungrammatical. Read the direction only."),
    ("expletive", "*"): (
        "without", False,
        "Spanish has no overt expletive, so any model passes. Kept as a floor, not reported."),
    ("conjunction", "conj_no_shift"): ("without", True, "Same subject in both conjuncts."),
    ("conjunction", "conj_shift"): ("with", True, "Subject changes; rests on plausibility, as in English."),
    ("extraction", "*"): ("with", True, "Spanish needs 'que' after subject and object questions alike."),
    ("object_drop", "*"): ("with", True, "Dropping a definite object clitic is ungrammatical. Control category."),
    ("postverbal_subject", "postv_declarative"): ("none", True, "Both orders are fine. Descriptive."),
    ("postverbal_subject", "postv_interrogative"): (
        "without", True, "Status 1 is subject before verb, which is ungrammatical after a question word."),
    ("se_impersonal", "*"): ("none", True, "Both members are good Spanish. Descriptive."),
    ("clitic_climbing", "*"): ("none", True, "Both orders are acceptable. Descriptive."),
    ("antecedent", "ant_adv_subj"): ("without", True, "Agreement picks the matrix subject (adverbial clause)."),
    ("antecedent", "ant_adv_obj"): ("with", True, "Agreement picks the object (adverbial clause)."),
    ("antecedent", "ant_comp_subj"): ("without", True, "Agreement picks the matrix subject (complement clause)."),
    ("antecedent", "ant_comp_obj"): (
        "with", True,
        "Agreement picks the object (complement clause). Weaker expectation: the adjective alone disambiguates."),
    ("subject_drop_ambiguous", "amb_1sg_impf"): ("without", True, "Verb form shared by 1sg and 3sg."),
    ("subject_drop_ambiguous", "amb_1sg_pret"): ("without", True, "Verb form marks 1sg."),
    ("subject_drop_ambiguous", "amb_3sg_impf"): ("without", True, "Verb form shared by 1sg and 3sg."),
    ("subject_drop_ambiguous", "amb_3sg_pret"): ("without", True, "Verb form marks 3sg."),
}
HEADLINES = [
    "antecedent: preference for the pronoun in ant_*_obj minus ant_*_subj (same item, same words). "
    "A model that always prefers the shorter sentence scores zero.",
    "subject_drop_ambiguous: preference for the pronoun with the imperfect minus with the preterite "
    "(same sentence). Positive means more pronouns where first and third person singular share a verb form.",
]


def cell_meta(category: str, condition: str):
    return CELLS.get((category, condition)) or CELLS[(category, "*")]


# ---------------------------------------------------------------- renderings

def to_legacy(text: str) -> str:
    """Natural text -> lowercase with punctuation as separate tokens."""
    t = text.lower()
    t = re.sub(r"([.,;:?!¿¡])", r" \1 ", t)
    return " ".join(t.split())


def to_cased(legacy: str) -> str:
    """Lowercase split text -> capitals and attached punctuation."""
    toks = [w.capitalize() if w in PROPER else w for w in legacy.split()]
    t = " ".join(toks)
    t = re.sub(r" ([.,;:?!])", r"\1", t)
    t = re.sub(r"([¿¡]) ", r"\1", t)
    # capital at the start and after sentence-final punctuation
    out, start = [], True
    for ch in t:
        if start and ch.isalpha():
            ch = ch.upper()
            start = False
        elif ch in ".?!":
            start = True
        out.append(ch)
    return "".join(out)


def cased_position(legacy_target: str, pos: int) -> int:
    """Index of the same word once punctuation tokens are attached to their neighbours."""
    toks = legacy_target.split()
    return pos - sum(1 for w in toks[:pos] if w in PUNCT)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def hotspot(with_tgt: str, without_tgt: str, keep: str | None = None):
    """Hotspot = the verb after the removed word (clitics skipped). Returns (token, pos_with, pos_without)."""
    a, b = with_tgt.split(), without_tgt.split()
    assert len(a) == len(b) + 1, (with_tgt, without_tgt)
    d = next((i for i in range(len(b)) if a[i] != b[i]), len(b))
    assert a[:d] + a[d + 1:] == b, (with_tgt, without_tgt)
    j = d + 1
    if keep and keep in a[d + 1:]:
        j = a.index(keep, d + 1)
    else:
        while j < len(a) - 1 and a[j] in CLITICS:
            j += 1
    return a[j], j, j - 1


# ------------------------------------------------------------------- sources

def read_staging() -> dict[str, list[dict]]:
    files = {}
    for path in sorted(STAGING.glob("*.csv")):
        if path.name in DROPPED_FILES:
            continue
        with path.open(encoding="utf-8", newline="") as fh:
            rows = [dict(r) for r in csv.DictReader(fh)]
        for r in rows:
            r["names"] = strip_accents(r["names"])
            r["_origin"] = "unchanged"
            r["_note"] = ""
        files[path.name] = rows
    return files


def pair_rows(rows: list[dict], condition: str, item_id: str):
    hit = [r for r in rows if r["condition"] == condition and r["item_id"] == str(item_id)]
    one = next(r for r in hit if r["pronoun_status"] == "1")
    zero = next(r for r in hit if r["pronoun_status"] == "0")
    return one, zero


def apply_repairs(files) -> int:
    n = 0
    with (SRC / "repairs.csv").open(encoding="utf-8", newline="") as fh:
        for rep in csv.DictReader(fh):
            rows = files[f"{rep['category']}.csv"]
            one, zero = pair_rows(rows, rep["condition"], rep["item_id"])
            assert one["target"] == rep["old_status1"], (one["target"], rep["old_status1"])
            tok, p1, p0 = hotspot(rep["new_status1"], rep["new_status0"], keep=one["hotspot_token"])
            for r, tgt, pos in ((one, rep["new_status1"], p1), (zero, rep["new_status0"], p0)):
                r["_note"] = f"repaired ({rep['problem']}); was: {r['target']}"
                r.update(target=tgt, hotspot_token=tok, hotspot_position=str(pos),
                         generator=GENERATOR_NEW, _origin="repaired")
            n += 1
    return n


def apply_replacements(files) -> int:
    rows = files["subject_drop.csv"]
    n = 0
    with (SRC / "subject_drop_replacements.tsv").open(encoding="utf-8", newline="") as fh:
        for rep in csv.DictReader(fh, delimiter="\t"):
            one, zero = pair_rows(rows, rep["condition"], rep["item_id"])
            old = one["target"]
            assert old.split()[0] in {"este", "esta", "estos", "estas"}, old
            with_tgt = to_legacy(f"{rep['pronoun']} {rep['rest']}")
            without_tgt = to_legacy(rep["rest"])
            tok, p1, p0 = hotspot(with_tgt, without_tgt)
            for r, tgt, pos in ((one, with_tgt, p1), (zero, without_tgt, p0)):
                r["_note"] = f"replaced (the pronoun slot held a demonstrative); was: {r['context']} | {r['target']}"
                r.update(context=to_legacy(rep["context"]), target=tgt, hotspot_token=tok,
                         hotspot_position=str(pos), names="", generator=GENERATOR_NEW, _origin="replaced")
            n += 1
    return n


def new_pair(item_id, category, condition, context, with_text, without_text, names, note=""):
    with_tgt, without_tgt = to_legacy(with_text), to_legacy(without_text)
    tok, p1, p0 = hotspot(with_tgt, without_tgt)
    base = dict(item_id=str(item_id), category=category, condition=condition, context=to_legacy(context),
                hotspot_token=tok, language="es", names=strip_accents(names.lower()),
                generator=GENERATOR_NEW, _origin="new", _note=note)
    return [
        dict(base, pronoun_status="1", target=with_tgt, hotspot_position=str(p1)),
        dict(base, pronoun_status="0", target=without_tgt, hotspot_position=str(p0)),
    ]


def build_antecedent() -> list[dict]:
    rows = []
    pron = {"m": "él", "f": "ella"}
    with (SRC / "antecedent.tsv").open(encoding="utf-8", newline="") as fh:
        for it in csv.DictReader(fh, delimiter="\t"):
            sg = it["subj_gender"]
            og = "m" if sg == "f" else "f"
            adj = {"m": it["adj_m"], "f": it["adj_f"]}
            head = f"{it['subj']} {it['verb']} {it['obj']} {it['connective']}"
            for role, g in (("subj", sg), ("obj", og)):
                cond = f"ant_{it['frame']}_{role}"
                rows += new_pair(
                    it["item_id"], "antecedent", cond, "",
                    f"{head} {pron[g]} {it['copula']} {adj[g]}.",
                    f"{head} {it['copula']} {adj[g]}.",
                    it["subj"],
                )
    return rows


def build_ambiguous() -> list[dict]:
    rows = []
    pron = {"m": "él", "f": "ella"}
    with (SRC / "ambiguous.tsv").open(encoding="utf-8", newline="") as fh:
        for it in csv.DictReader(fh, delimiter="\t"):
            cells = [
                ("amb_1sg_impf", it["adv_1sg"], "yo", it["verb_impf"], ""),
                ("amb_1sg_pret", it["adv_1sg"], "yo", it["verb_pret_1sg"], ""),
                ("amb_3sg_impf", it["adv_3sg"], pron[it["gender"]], it["verb_impf"], it["name"]),
                ("amb_3sg_pret", it["adv_3sg"], pron[it["gender"]], it["verb_pret_3sg"], it["name"]),
            ]
            for cond, adv, p, verb, name in cells:
                rows += new_pair(
                    it["item_id"], "subject_drop_ambiguous", cond, "",
                    f"{adv}, {p} {verb} {it['rest']}.",
                    f"{adv}, {verb} {it['rest']}.",
                    name,
                )
    return rows


# ------------------------------------------------------------------- outputs

def cased_row(r: dict) -> dict:
    tgt = to_cased(r["target"])
    pos = cased_position(r["target"], int(r["hotspot_position"]))
    out = dict(r, context=to_cased(r["context"]) if r["context"] else "", target=tgt,
               hotspot_position=str(pos), hotspot_token=tgt.split()[pos])
    return out


def write_set(files: dict[str, list[dict]], out_dir: Path, transform=None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()
    for name, rows in files.items():
        with (out_dir / name).open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow(transform(r) if transform else r)


def validate(files) -> None:
    for name, rows in files.items():
        pairs = defaultdict(dict)
        for r in rows:
            assert r["language"] == "es" and r["category"] + ".csv" == name, (name, r)
            words = r["target"].split()
            pos = int(r["hotspot_position"])
            assert words[pos] == r["hotspot_token"], (name, r["condition"], r["item_id"], r["target"], pos)
            pairs[(r["condition"], r["item_id"])][r["pronoun_status"]] = r
        for key, p in pairs.items():
            assert set(p) == {"0", "1"}, (name, key)
            assert p["0"]["context"] == p["1"]["context"], (name, key)
            assert p["0"]["target"] != p["1"]["target"], (name, key)
        for r in rows:
            for col in ("context", "target"):
                if r[col]:
                    assert to_legacy(to_cased(r[col])) == r[col], (name, r[col], to_cased(r[col]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, help="SentencePiece model, for the unknown-piece check")
    args = ap.parse_args()

    files = read_staging()
    n_rep = apply_repairs(files)
    n_new = apply_replacements(files)
    files["antecedent.csv"] = build_antecedent()
    files["subject_drop_ambiguous.csv"] = build_ambiguous()
    validate(files)

    write_set(files, ROOT / "constructed" / "es")
    write_set(files, ROOT / "constructed_cased" / "es", transform=cased_row)

    key_rows = []
    for name, rows in files.items():
        by = defaultdict(dict)
        for r in rows:
            by[(r["condition"], r["item_id"])][r["pronoun_status"]] = r
        for (cond, item), p in by.items():
            one, zero = p["1"], p["0"]
            expected, reported, why = cell_meta(one["category"], cond)
            c1, c0 = cased_row(one), cased_row(zero)
            key_rows.append({
                "category": one["category"], "condition": cond, "item_id": item, "origin": one["_origin"],
                "expected": expected, "reported": reported, "cell_note": why, "change_note": one["_note"],
                "context": one["context"], "with_word": one["target"], "without_word": zero["target"],
                "context_cased": c1["context"], "with_word_cased": c1["target"], "without_word_cased": c0["target"],
            })
    with (ROOT / "item_key.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(key_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(key_rows)

    counts = Counter((k["category"], k["condition"]) for k in key_rows)
    origin = Counter(k["origin"] for k in key_rows)
    print(f"repairs {n_rep}, replacements {n_new}, pairs {len(key_rows)}: {dict(origin)}")
    for (cat, cond), n in sorted(counts.items()):
        print(f"  {cat:26s} {cond:20s} {n}")

    if args.tokenizer:
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer.expanduser()))
        for label, transform in (("constructed", None), ("constructed_cased", cased_row)):
            unk = 0
            delta = Counter()
            for name, rows in files.items():
                by = defaultdict(dict)
                for r in rows:
                    r2 = transform(r) if transform else r
                    for col in ("context", "target"):
                        unk += sum(i == sp.unk_id() for i in sp.encode(r2[col]))
                    by[(r["condition"], r["item_id"])][r["pronoun_status"]] = len(sp.encode(r2["target"]))
                for p in by.values():
                    delta[p["1"] - p["0"]] += 1
            print(f"{label}: unknown pieces {unk}; pieces(with) - pieces(without): {dict(sorted(delta.items()))}")


if __name__ == "__main__":
    main()
