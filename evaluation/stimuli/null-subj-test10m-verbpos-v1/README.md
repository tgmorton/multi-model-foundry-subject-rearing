# null-subj-test10m-verbpos-v1

Verb x position balanced null-subject pairs. Benchmark name: `null_subj_test10m_verbpos_v1`. Built 2026-12-07.

**Status: not vetted.** No person has read these items. 575 of the 1,573 were accepted by a model
reader in earlier draws; the other 998 are unread. `manifest.json` has `"vetted": false`, so
`eval_v2_cell.py` refuses the root until the unread items are reviewed and the root is rebuilt (see "Before scoring").

## What it is for

The decile-graded sets balance recoverability. They cannot show whether a model's preference for the overt subject
depends on the verb after the subject or on where the subject stands: only 21 verbs had 8 or more main-clause items,
and the verbs CHILDES speakers drop before most (looks, sounds, goes, fell) were too rare. This set balances those two
factors and carries recoverability as a covariate.

## Design

- **Items.** Main-clause subject pronouns from the unseen test split (test_10M), each with its real preceding context
  (up to 45 words). One pair per item: the sentence as written, and the same sentence with the pronoun deleted.
  Same pair format and columns as the decile roots; one category (`subject_drop`), baseline text only.
- **Verb** (`verb`): the word right after the pronoun as written, lowercase. "can't" is a different word from "can",
  so every verb here is the plain form. Only verbs and auxiliaries (`verb_pos`). 44 verbs chosen to span the range of
  CHILDES drop shares.
- **Position** (`position3`), 12 items per verb in each:
  - `line_initial`: the pronoun is the first word of its corpus line (utterance-initial).
  - `sentence_initial`: it starts a sentence inside a line.
  - `after_marker`: only discourse material stands before it in its sentence ("No, I ...", "And then he ...").
  - `utterance_initial` (= line_initial) and `clause_initial` (= not after_marker) are the two two-way cuts.
- **Condition label** in the stimulus file: `<verb>_<position3>` (132 conditions).
- **Within a cell** the draw spreads over source group (conversation / subtitles / written), then person, as evenly
  as the candidates allow. Items accepted in an earlier review are taken first, then a fixed pseudo-random order.
  No two items are within 6 lines of each other in a corpus file.
- **Covariates, not balanced:** `decile` / `surp_item` (robbi, item as the rater's whole input), `decile_corpus` /
  `surp_corpus` (robbi, full corpus surroundings), `surp_rater_base_s18500` / `decile_rater_base_s18500` (the base
  rater at step 18,500 of 23,000, an interim checkpoint), `person`, `genre_group`, `stem`, `negated` (verb followed
  by not / never), `question` (sentence ends in "?"), `null_bare_verb`.
- **CHILDES drop share** per verb (`childes_drop_share`): among dropped subjects (main set: the verb form rules out or
  makes unlikely an imperative) and spoken pronoun subjects of the same speakers in CHILDES, the share dropped before
  that word. Set only for words with at least 25 dropped and 25 spoken sites; `childes_drop_share_raw` and the two
  counts are always given. Source: `data/recoverability/analysis/natural_drop/sites_scored.parquet`.

## Counts

1,573 items in 132 cells. Person: 3sg 530, 1sg 364, 3pl 241, 2 219, 1pl 219.

| verb | line-initial | sentence-initial | after marker | CHILDES drop share | raw share | dropped / spoken sites |
|---|---|---|---|---|---|---|
| will | 12 | 12 | 12 | 0.05 | 0.05 | 50 / 867 |
| am | 12 | 12 | 12 | 0.06 | 0.06 | 79 / 1264 |
| like | 12 | 12 | 12 | 0.16 | 0.16 | 86 / 444 |
| know | 12 | 12 | 12 | 0.17 | 0.17 | 168 / 826 |
| would | 12 | 12 | 12 | 0.20 | 0.20 | 50 / 205 |
| could | 12 | 12 | 12 | 0.22 | 0.22 | 51 / 186 |
| are | 12 | 12 | 12 | 0.22 | 0.22 | 411 / 1483 |
| can | 12 | 12 | 12 | 0.23 | 0.23 | 253 / 853 |
| have | 12 | 12 | 12 | 0.24 | 0.24 | 341 / 1098 |
| should | 12 | 12 | 12 | 0.26 | 0.26 | 29 / 83 |
| were | 12 | 12 | 12 | 0.33 | 0.33 | 100 / 207 |
| is | 12 | 12 | 12 | 0.40 | 0.40 | 2000 / 2993 |
| wanted | 12 | 12 | 12 | 0.41 | 0.41 | 38 / 55 |
| was | 12 | 12 | 12 | 0.50 | 0.50 | 570 / 563 |
| saw | 12 | 12 | 12 | 0.59 | 0.59 | 128 / 89 |
| looked | 12 | 12 | 12 | 0.62 | 0.62 | 48 / 29 |
| did | 12 | 12 | 12 | 0.63 | 0.63 | 453 / 268 |
| wants | 12 | 12 | 12 | 0.63 | 0.63 | 82 / 48 |
| think | 12 | 12 | 12 | 0.63 | 0.63 | 1299 / 753 |
| said | 12 | 12 | 12 | 0.64 | 0.64 | 390 / 217 |
| had | 12 | 12 | 12 | 0.66 | 0.66 | 343 / 177 |
| want | 12 | 12 | 12 | 0.67 | 0.67 | 1502 / 724 |
| does | 12 | 12 | 12 | 0.68 | 0.68 | 199 / 93 |
| says | 12 | 12 | 12 | 0.69 | 0.69 | 148 / 67 |
| thought | 12 | 12 | 12 | 0.70 | 0.70 | 256 / 110 |
| called | 12 | 12 | 12 | 0.70 | 0.70 | 59 / 25 |
| forgot | 12 | 10 | 12 | 0.70 | 0.70 | 104 / 45 |
| has | 12 | 12 | 12 | 0.72 | 0.72 | 352 / 140 |
| heard | 12 | 12 | 12 | 0.72 | 0.72 | 69 / 27 |
| went | 12 | 12 | 12 | 0.72 | 0.72 | 496 / 190 |
| gave | 12 | 12 | 12 | 0.74 | 0.74 | 75 / 27 |
| need | 12 | 12 | 12 | 0.74 | 0.74 | 626 / 218 |
| love | 12 | 11 | 12 | 0.78 | 0.78 | 312 / 86 |
| took | 12 | 12 | 12 | 0.79 | 0.79 | 178 / 46 |
| found | 12 | 12 | 12 | 0.80 | 0.80 | 296 / 76 |
| told | 12 | 12 | 12 | 0.81 | 0.81 | 158 / 38 |
| made | 12 | 12 | 12 | 0.82 | 0.82 | 233 / 52 |
| came | 12 | 12 | 12 | 0.87 | 0.87 | 220 / 33 |
| got | 12 | 12 | 12 | 0.88 | 0.88 | 4089 / 556 |
| fell | 12 | 9 | 12 | 0.89 | 0.89 | 328 / 39 |
| goes | 12 | 12 | 12 | 0.90 | 0.90 | 1125 / 121 |
| looks | 12 | 12 | 12 | 0.97 | 0.97 | 2399 / 87 |
| sounds | 12 | 7 | 12 |  | 0.99 | 415 / 6 |
| makes | 12 | 12 | 12 |  | 0.94 | 336 / 23 |

Cells short of 12: sounds sentence_initial 7; fell sentence_initial 9; forgot sentence_initial 10; love sentence_initial 11.

Source group by position:

| | conversation | subtitles | written |
|---|---|---|---|
| line_initial | 214 | 209 | 105 |
| sentence_initial | 53 | 107 | 357 |
| after_marker | 194 | 191 | 143 |

## Read with care

- **Position is confounded with source at the `sentence_initial` level.** In conversation a line is one utterance, so
  sentences that start inside a line come mostly from written text. `line_initial` against `after_marker` is the clean
  contrast (similar source mixes); include source as a covariate, or leave `sentence_initial` out.
- **`sounds` and `makes` have no `childes_drop_share`:** too few spoken sites in CHILDES (6 and 23). Their raw shares
  are 0.99 and 0.94.
- **Verb form limits person.** am is 1sg; is, has, does, says, goes, looks, sounds, makes, wants are 3sg.
- **238 items are flagged `null_bare_verb`:** deleting the pronoun leaves a bare verb form first
  (think 36, know 36, want 36, like 36, love 35, need 34, have 23, forgot 2). These verbs are in the set because CHILDES speakers drop before them and an
  imperative reading is unlikely. Bare action verbs (go, do, see, get, ...) were left out of the verb list.
- **The CHILDES shares come from a drop set that only admits verb forms that cannot be commands,** so they are
  comparable across the verbs here but say nothing about bare action verbs.
- **Deciles skew to the less recoverable end** (robbi item decile 9 holds 441 items): nothing was
  balanced on recoverability.
- Candidates never have a contracted pronoun ("I'm", "he's"), so am / is / are / will / have / would appear only in
  full form. Child speech is not in the candidates.

## Choices made while building (2026-12-07)

1. Three position levels, 12 items each, instead of two: the candidates allow it, and it separates "starts an
   utterance" from "starts a sentence inside a line".
2. Sentences that open with a dash or a quote mark are left out (4,166 candidates). A dash opens a new speaker turn
   in subtitles, so those pronouns were labelled sentence-initial while opening an utterance.
3. Restarts across the sentence break are left out (472): the context ends in the very pronoun the sentence opens with.
4. Items where deleting the pronoun does not give exactly the null version are left out (2,953, mostly quote-initial).
5. Bare stative verbs are kept and flagged, not excluded.
6. Items rejected in any earlier review are never drawn; accepted ones are preferred.
7. Same limits as the decile sets: target 4-20 words, at most 110 rater tokens, `sample_sets.clean()` surface checks.
8. Verbs with CHILDES support that were left out as too thin: broke, comes, needs, likes, gets, missed.

## Automatic checks run

Manifest hashes match the files; every item has one overt and one null row with the same context; deleting the
pronoun gives the null version; no duplicate target or context; no two items within 6 lines; hotspot positions match.
No tokenizer check was run (none exists for the decile roots either).

## Before scoring

1. Review the 998 unread items (`review_batches.py export` output is in
   `~/.cache/subject-drop/overnight/verbpos/review/`), merge the verdicts, redraw with the rejected ids excluded.
2. Rebuild with `~/.cache/subject-drop/overnight/verbpos/build_root.sh vetted`, commit and push (pods clone the
   pushed commit).
3. Launch with the commands in `~/.cache/subject-drop/overnight/verbpos/launch_commands.sh`.

Models trained on other conditions need the matching rendering (`condition_root_from_parse.py`); only baseline text
is here.

## Files

- `baseline/en/subject_drop.csv`: the pairs (overt and null rows).
- `item_key.csv`: one row per item with every label and score above.
- `verb_position_counts.csv`: drawn and available items per verb and position, with the CHILDES counts.
- `childes_verb_drop_share.csv`: CHILDES counts for every word after the subject slot.
- `shortfall.csv`: the cells short of 12.
- Built by `analysis/recoverability/eval_stimuli/sample_verbpos.py` and `build_stimuli_root.py`.
