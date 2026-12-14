# Spanish null-subject stimuli, version 2

Built 2026-12-10. **Not vetted.** A native speaker has not checked these items yet; `manifest.json` says
`"vetted": false`. Score them only under benchmark names ending in `_provisional`.

The previous version is untouched at `evaluation/stimuli/null-subj-v2/staging/es/` (696 pairs). The audit that
led to this version is `docs/eval_stimuli/spanish_audit_2026-12-08.md`.

## What is here

| Folder | Pairs | What it is |
|---|---:|---|
| `constructed/es/` | 744 | Written items, lowercase with punctuation split off (the convention the English sets use) |
| `constructed_cased/es/` | 744 | The same items with capitals and attached punctuation, as in the training text |
| `natural/es/` | see `manifest.json` | Real subject sites from held-out text, first and second person |
| `src/` | | The authored sources for the new and changed items |
| `review/` | | Sheets for the native-speaker check (`native_check.xlsx`, and the same as CSV) |
| `item_key.csv` | 744 rows | One row per constructed pair: both renderings, origin, what is expected, what changed |

Each folder is a `--stimuli_dir` for `scripts/eval_v2_cell.py` (it holds an `es/` directory of CSVs in the
usual eleven columns). `pronoun_status` 1 is always the member that contains the word.

## What changed from version 1

| Change | Pairs | Where |
|---|---:|---|
| New: antecedent items | 96 | `antecedent.csv` |
| New: verb forms shared by first and third person singular | 96 | `subject_drop_ambiguous.csv` |
| New: real text | all of `natural/` | `natural_subject.csv` |
| Replaced: third-person items whose "pronoun" was a demonstrative (*esta*, *estos*) now have human referents | 20 | `subject_drop.csv` |
| Repaired: mood, missing prepositions, calques, translated weather sentences | 23 | five files; old wording is in `item_key.csv` |
| Dropped: `subject_drop_no_agreement` (root infinitives, where both members are ungrammatical) | 144 | only in version 1 |
| Unchanged | 509 | |

Two cells are kept but marked `reported: false` in the manifest:

- `expletive`: Spanish has no overt expletive, so every model passes. A floor, not a result.
- `embedded_drop / emb_noncoref`: the verb ending already rules out the matrix subject, so the pronoun is not
  needed. The antecedent cells replace it.

## The three new measures

All three are differences between two cells that use the same words, so a model that simply prefers the
shorter sentence, or the more frequent word, scores zero.

**1. Antecedent** (`ant_adv_*`, `ant_comp_*`; 48 items, four versions each)

```
Ana saludó a Pedro cuando estaba cansada.        no pronoun, subject reading     (expected)
Ana saludó a Pedro cuando ella estaba cansada.   pronoun, subject reading
Ana saludó a Pedro cuando estaba cansado.        no pronoun, object reading
Ana saludó a Pedro cuando él estaba cansado.     pronoun, object reading         (expected)
```

- Measure: preference for the pronoun in the object-reading pair minus the subject-reading pair.
- This is the position-of-antecedent pattern (Carminati 2002 for Italian; Alonso-Ovalle et al. 2002 for
  Spanish): a null subject looks to the subject, an overt pronoun to something else.
- Half the items have a woman as subject and half a man, so *él* and *ella* are balanced across the two
  readings.
- Only *cuando* and *mientras* are used in the adverbial frame. *Porque* and *aunque* carry their own bias
  towards one referent.
- The complement frame (*Ana le dijo a Carlos que …*) is the weaker test: the adjective alone settles who is
  meant.

**2. Verb forms shared by first and third person singular** (`amb_*`; 24 items, each in first and third person)

```
Cuando llegué a Madrid, (yo) trabajaba en un banco.    imperfect: same form for yo and él/ella
Cuando llegué a Madrid, (yo) trabajé en un banco.      preterite: yo and él/ella have different forms
```

- Measure: preference for the pronoun with the imperfect minus with the preterite.
- Corpus studies of Spanish report somewhat more overt pronouns with the ambiguous forms. The question is
  whether a model does the same.
- The person is fixed inside the sentence by the first clause, so the item does not rely on a previous
  sentence.
- The conditional (*cantaría*) is also ambiguous but has no twin that fits the same sentence, so it is not
  included.
- Thing to check: whether the preterite version is natural in each item, or the tense feels forced.

**3. Real text** (`nat_overt_*`, `nat_null_*`)

- Lines from held-out text that begin with a first- or second-person verb, with or without its pronoun.
- Where the writer used the pronoun, the pair is the line and the line without it. Where the writer dropped
  it, the pair is the line and the line with the pronoun added. The verb ending says which pronoun.
- Measure: preference for the pronoun at sites where a writer used one minus sites where a writer did not,
  for the same person and the same verbs.
- No context sentence. Filters and counts are in `natural/sampling_log.txt` and the docstring of
  `scripts/sample_es_natural_sites.py`.

## Two facts about the Spanish corpus that limit these items

Both were found on 2026-12-10 while building this version.

- **The Spanish training text is shuffled line by line.** Of about 20,000 adjacent training lines checked in
  each of CHILDES, child narratives, GRERLI, Vikidia, QED, Leipzig and Europarl, none were adjacent in the
  source. Three consecutive subtitle lines sat at source lines 14,795, 1,842,249 and 2,965,243. The spoken
  corpus is the exception (about two thirds of adjacent pairs are still in order); Gutenberg was not measured
  but reads as shuffled fragments of wrapped lines. So a Spanish-trained model has almost never seen a sentence
  together with the one before it. The English corpus is in document order. Consequences:
  - items with a context sentence (most of version 1) ask a Spanish model to use something it had no chance
    to learn; the new items put everything inside one sentence for this reason;
  - context effects cannot be compared between the English and Spanish models.
- **`raw/es/test_10M` is a copy of `raw/es/pull_10M`** (identical files). It is held out for baseline models,
  which never use the pool, but not for any Spanish condition that backfills from the pool. The real-text items
  come from it and should be redrawn before they are used on such a condition.

## Formats

`constructed` and `constructed_cased` hold the same 744 pairs. The cased rendering capitalises sentence
starts and the names listed in `scripts/build_es_stimuli_v2.py`, and attaches punctuation. With the Spanish
tokenizer, lowercase names split into odd pieces (`ana` is two pieces, `Ana` one) and `¿ quién` is never seen
in training, so the cased set is the one closer to what the models were trained on. Scoring both shows how
much that matters.

In the cased rendering the two members of a sentence-initial pair differ in more than one piece (`Ella
muestra …` against `Muestra …`), so read it with the frequency-corrected score as well as the usual one.

## Rebuilding

```bash
uv run --no-project --with sentencepiece python scripts/build_es_stimuli_v2.py --tokenizer <es_shared_unigram/tokenizer.model>
python scripts/sample_es_natural_sites.py --heldout <dir of *.test> --train <dir of *.train> --out evaluation/stimuli/null-subj-es-v2/natural
uv run --no-project --with openpyxl python scripts/finalize_es_stimuli_v2.py
```

To apply the native speaker's corrections: edit the files in `src/`, rebuild, and set `vetted` in the manifest
by hand once the review is recorded.
