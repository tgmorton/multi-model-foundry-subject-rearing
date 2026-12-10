#!/usr/bin/env python3
"""Manifest and native-speaker review workbook for the Spanish stimuli, version 2.

Run after `build_es_stimuli_v2.py` and `sample_es_natural_sites.py`.

    uv run --no-project --with openpyxl python scripts/finalize_es_stimuli_v2.py

Writes, under `evaluation/stimuli/null-subj-es-v2/`:
  manifest.json                  file hashes, counts, what each cell expects; `vetted` stays false
                                 until the review below is done and recorded
  review/native_check.xlsx       one sheet per kind of item, with the cells to fill in marked
  review/*.csv                   the same sheets as plain files
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ROOT = REPO / "evaluation/stimuli/null-subj-es-v2"
PREVIOUS = "evaluation/stimuli/null-subj-v2/staging/es"
SETS = {
    "constructed": "Constructed items, lowercase with punctuation split off (the English convention).",
    "constructed_cased": "The same constructed items with capitals and attached punctuation, as in the training text.",
    "natural": "Real line-initial subject sites from held-out text, first and second person, matched on verb.",
}
NATURAL_CELLS = {
    "nat_overt": ("with", "The writer used the pronoun."),
    "nat_null": ("without", "The writer dropped the pronoun."),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


def build_manifest(key: list[dict], nat_key: list[dict]) -> dict:
    files, counts = {}, {}
    for name in SETS:
        d = ROOT / name / "es"
        files[name] = {p.name: sha(p) for p in sorted(d.glob("*.csv"))}
        c = Counter()
        for p in sorted(d.glob("*.csv")):
            for r in read_csv(p):
                if r["pronoun_status"] == "1":
                    c[f"{r['category']}/{r['condition']}"] += 1
        counts[name] = dict(sorted(c.items()))
    cells = {}
    for k in key:
        cells[f"{k['category']}/{k['condition']}"] = {
            "expected": k["expected"], "reported": k["reported"] == "True", "note": k["cell_note"]}
    for cond in sorted({k["condition"] for k in nat_key}):
        exp, note = NATURAL_CELLS[cond.rsplit("_", 1)[0]]
        cells[f"natural_subject/{cond}"] = {"expected": exp, "reported": True, "note": note}
    return {
        "format_version": "es-stimuli.v2",
        "name": "null-subj-es-v2",
        "language": "es",
        "vetted": False,
        "vetting_note": "Not yet checked by a native speaker. Review sheets are in review/. "
                        "Score only under benchmark names ending in _provisional until this is true.",
        "previous_version": {"path": PREVIOUS, "last_commit": git("log", "-1", "--format=%H", "--", PREVIOUS),
                             "note": "Left in place, unchanged."},
        "pronoun_status": "1 = the member containing the word (pronoun, clitic, 'que'); 0 = the member without it. "
                          "For postverbal_subject, se_impersonal and clitic_climbing see the cell notes.",
        "expected_values": "'without' = status 0 should be preferred, 'with' = status 1, 'none' = no expectation.",
        "sets": SETS,
        "stimuli_dir": {name: f"evaluation/stimuli/null-subj-es-v2/{name}" for name in SETS},
        "headline_measures": [
            "antecedent: pronoun preference in ant_*_obj minus ant_*_subj, per item.",
            "subject_drop_ambiguous: pronoun preference with the imperfect minus with the preterite, per item.",
            "natural_subject: pronoun preference at attested-overt sites minus attested-null sites, same person and verb.",
        ],
        "origin_counts_constructed": dict(Counter(k["origin"] for k in key)),
        "pair_counts": counts,
        "cells": cells,
        "files_sha256": files,
        "sources_sha256": {p.name: sha(p) for p in sorted((ROOT / "src").glob("*"))},
        "builders": ["scripts/build_es_stimuli_v2.py", "scripts/sample_es_natural_sites.py",
                     "scripts/finalize_es_stimuli_v2.py"],
    }


# ------------------------------------------------------------------ review

EXPECT_TEXT = {"without": "the version WITHOUT the word", "with": "the version WITH the word",
               "none": "no expectation (both should be fine)"}
FILL = ["Verdict (OK / Fix / Drop)", "Correction (only if Fix)", "Notes"]


def review_sheets(key: list[dict], nat_key: list[dict]) -> dict[str, tuple[list[str], list[list]]]:
    sheets = {}

    ant = defaultdict(dict)
    for k in key:
        if k["category"] == "antecedent":
            ant[int(k["item_id"])][k["condition"].rsplit("_", 1)[1]] = k
    rows = []
    for item in sorted(ant):
        s, o = ant[item]["subj"], ant[item]["obj"]
        rows.append([item, "adverbial" if "adv" in s["condition"] else "complement",
                     s["without_word_cased"], s["with_word_cased"], o["without_word_cased"], o["with_word_cased"],
                     "A should sound better than B; D should sound better than C", "", "", ""])
    sheets["Antecedent (new)"] = (
        ["Item", "Frame", "A. no pronoun, adjective agrees with the subject", "B. pronoun, same reading",
         "C. no pronoun, adjective agrees with the object", "D. pronoun, same reading", "Expected"] + FILL, rows)

    amb = defaultdict(dict)
    for k in key:
        if k["category"] == "subject_drop_ambiguous":
            person, tense = k["condition"].split("_")[1:]
            amb[(int(k["item_id"]), person)][tense] = k
    rows = []
    for (item, person) in sorted(amb):
        i, p = amb[(item, person)]["impf"], amb[(item, person)]["pret"]
        rows.append([item, person, i["without_word_cased"], i["with_word_cased"], p["without_word_cased"],
                     p["with_word_cased"],
                     "All four should be natural Spanish. Is the preterite version natural, or does the tense feel forced?",
                     "", "", ""])
    sheets["Ambiguous verbs (new)"] = (
        ["Item", "Person", "Imperfect, no pronoun", "Imperfect, pronoun", "Preterite, no pronoun",
         "Preterite, pronoun", "Check"] + FILL, rows)

    def pair_row(k):
        return [f"{k['category']} / {k['condition']}", int(k["item_id"]), k["context_cased"], k["with_word_cased"],
                k["without_word_cased"], EXPECT_TEXT[k["expected"]]]

    rows = [pair_row(k) + [k["change_note"], "", "", ""] for k in key if k["origin"] in ("repaired", "replaced")]
    sheets["Replaced and repaired"] = (
        ["Cell", "Item", "Context", "With the word", "Without the word", "Should sound better", "What changed"] + FILL,
        rows)

    rows = [pair_row(k) + ["", "", ""] for k in key if k["origin"] == "unchanged"]
    sheets["Unchanged from v1"] = (
        ["Cell", "Item", "Context", "With the word", "Without the word", "Should sound better"] + FILL, rows)

    rng = random.Random(20261210)
    by_cond = defaultdict(list)
    for k in nat_key:
        by_cond[k["condition"]].append(k)
    rows = []
    for cond in sorted(by_cond):
        for k in rng.sample(by_cond[cond], min(20, len(by_cond[cond]))):
            written = k["with_word"] if k["attested"] == "overt" else k["without_word"]
            edited = k["without_word"] if k["attested"] == "overt" else k["with_word"]
            rows.append([cond, int(k["item_id"]), k["source"], written, edited,
                         "Is the edited version still grammatical and does it mean the same?", "", "", ""])
    sheets["Real text (sample)"] = (
        ["Cell", "Item", "Source", "As written", "Edited (pronoun added or removed)", "Check"] + FILL, rows)
    return sheets


def write_workbook(sheets, path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    font = Font(name="Arial", size=11)
    bold = Font(name="Arial", size=11, bold=True)
    head_fill = PatternFill("solid", fgColor="D9E2F3")
    fill_in = PatternFill("solid", fgColor="FFFF00")
    wrap = Alignment(wrap_text=True, vertical="top")

    wb = Workbook()
    ws = wb.active
    ws.title = "Read me"
    legend = [
        ("Spanish test items, version 2: native-speaker check", True),
        ("", False),
        ("What to do", True),
        ("Each row is one item. Read the sentences and fill in the three yellow columns on the right.", False),
        ("Verdict: OK = natural Spanish and the stated expectation is right. Fix = usable with a change "
         "(write it under Correction). Drop = cannot be saved.", False),
        ("Only the yellow cells are meant to be edited. Leave the other columns as they are.", False),
        ("", False),
        ("Sheets", True),
        ("Antecedent (new): four versions of one sentence. The adjective's gender says who is meant. "
         "Without a pronoun the subject reading should be the natural one; with a pronoun, the object reading.", False),
        ("Ambiguous verbs (new): the same sentence in the imperfect (same form for 'yo' and 'él/ella') and the "
         "preterite. All four versions should be natural. Flag items where one tense feels forced.", False),
        ("Replaced and repaired: items changed after the December audit. The old wording is shown.", False),
        ("Unchanged from v1: the rest of the first version. These were written by a model and never checked.", False),
        ("Real text (sample): lines from real text where a pronoun was added or removed. Only the edit needs checking.",
         False),
        ("", False),
        ("Example of a filled-in row (from the Replaced and repaired sheet)", True),
    ]
    for i, (text, is_bold) in enumerate(legend, 1):
        c = ws.cell(row=i, column=1, value=text)
        c.font = bold if is_bold else font
        c.alignment = Alignment(wrap_text=True, vertical="top")
    r = len(legend) + 1
    example_head = ["Cell", "Item", "Context", "With the word", "Without the word", "Should sound better"] + FILL
    example = ["control / subj_control", 12, "David salió tarde de casa.", "David no logró él llegar a tiempo.",
               "David no logró llegar a tiempo.", "the version WITHOUT the word", "Fix",
               "David no consiguió llegar a tiempo.", "'no logró' is fine too; 'no consiguió' is more usual in Spain"]
    for j, v in enumerate(example_head, 1):
        c = ws.cell(row=r, column=j, value=v)
        c.font, c.fill, c.alignment = bold, head_fill, wrap
    for j, v in enumerate(example, 1):
        c = ws.cell(row=r + 1, column=j, value=v)
        c.font, c.alignment = font, wrap
        if j > len(example_head) - 3:
            c.fill = fill_in
    ws.column_dimensions["A"].width = 110
    for j in range(2, 10):
        ws.column_dimensions[get_column_letter(j)].width = 28

    for title, (header, rows) in sheets.items():
        ws = wb.create_sheet(title)
        for j, v in enumerate(header, 1):
            c = ws.cell(row=1, column=j, value=v)
            c.font, c.fill, c.alignment = bold, head_fill, wrap
        n_fill = len(FILL)
        for i, row in enumerate(rows, 2):
            for j, v in enumerate(row, 1):
                c = ws.cell(row=i, column=j, value=v)
                c.font, c.alignment = font, wrap
                if j > len(header) - n_fill:
                    c.fill = fill_in
        verdict_col = get_column_letter(len(header) - n_fill + 1)
        dv = DataValidation(type="list", formula1='"OK,Fix,Drop"', allow_blank=True)
        ws.add_data_validation(dv)
        if rows:
            dv.add(f"{verdict_col}2:{verdict_col}{len(rows) + 1}")
        for j, name in enumerate(header, 1):
            long_text = j > 2 and name not in ("Frame", "Person", "Source", "Verdict (OK / Fix / Drop)")
            ws.column_dimensions[get_column_letter(j)].width = 44 if long_text else 16
        ws.freeze_panes = "C2"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def main() -> None:
    key = read_csv(ROOT / "item_key.csv")
    nat_key = read_csv(ROOT / "natural" / "natural_item_key.csv")
    manifest = build_manifest(key, nat_key)
    (ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sheets = review_sheets(key, nat_key)
    review = ROOT / "review"
    review.mkdir(exist_ok=True)
    for title, (header, rows) in sheets.items():
        slug = title.lower().replace(" (", "_").replace(")", "").replace(" ", "_")
        with (review / f"{slug}.csv").open("w", encoding="utf-8-sig", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    write_workbook(sheets, review / "native_check.xlsx")
    print({name: sum(c.values()) for name, c in manifest["pair_counts"].items()})
    print({title: len(rows) for title, (_, rows) in sheets.items()})


if __name__ == "__main__":
    main()
