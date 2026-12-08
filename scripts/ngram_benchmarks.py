"""Which corpora get n-gram cells and which benchmarks each cell is scored on.

No third-party imports: read by scripts/ngram_cell.py (in the pod) and scripts/render_ngram_job.py (on the laptop).

A cell's condition is the name of its corpus directory under manipulations/<lang>/. The stimuli it is scored on are
the rendering for the matching intervention, chosen the way scripts/eval_v2_cell.py chooses it for a neural cell:
a Study 2 slug pdrop2_<order><percent>_<short> maps to the long name of <short>, anything else is its own name.
"""
from __future__ import annotations

import re

SHORT2LONG = {"base": "baseline", "rmexpl": "remove_expletive_sentences", "impcase": "impoverish_case",
              "lemverb": "lemmatize_verbs", "enrichvm": "enrich_verbal_morphology"}
_PDROP2 = re.compile(r"pdrop2_[a-z0-9]+_(base|rmexpl|impcase|lemverb|enrichvm)$")


def stimulus_condition(condition: str) -> str:
    """The stimulus rendering a cell is scored on (same rule as eval_v2_cell.py)."""
    m = _PDROP2.match(condition)
    return SHORT2LONG[m.group(1)] if m else condition


def _root(name: str) -> str:
    return f"evaluation/stimuli/{name}"


MATCHED_V1 = ("null_subj_v2_condition_matched_v1", _root("null-subj-v2-matched-v1"))
MATCHED_V2 = ("null_subj_v2_condition_matched_v2", _root("null-subj-v2-matched-v2"))      # the fixed enrichment items
# Sets sampled from test_10M whose only rendering is the baseline one.
BASELINE_TEST10M = [
    ("null_subj_test10m_robbi_v1", _root("null-subj-test10m-robbi-v1")),
    ("null_subj_test10m_robbi_nat_traj_v1", _root("null-subj-test10m-robbi-nat-v1")),
    ("null_subj_test10m_rater_base_s18500_v1", _root("null-subj-test10m-rater-base-s18500-v1")),
    ("null_subj_test10m_verbpos_v1", _root("null-subj-test10m-verbpos-v1")),
]
# Decile sets built with each intervention's own rater; each holds that intervention's rendering.
OWN_RATER = {
    "impoverish_case": ("null_subj_test10m_rater_impcase_s21501_v1", _root("null-subj-test10m-rater-impcase-s21501-v1")),
    "lemmatize_verbs": ("null_subj_test10m_rater_lemverb_s7000_v1", _root("null-subj-test10m-rater-lemverb-s7000-v1")),
    "remove_expletive_sentences": ("null_subj_test10m_rater_rmexpl_s14000_v1",
                                   _root("null-subj-test10m-rater-rmexpl-s14000-v1")),
    "enrich_verbal_morphology": ("null_subj_test10m_rater_enrichvm_v1", _root("null-subj-test10m-rater-enrichvm-v1")),
}
# Spanish stimuli are the unaudited staging set: the key says so, and results under it are provisional.
SPANISH = [("null_subj_v2_es_staging_provisional", _root("null-subj-v2/staging"))]


def benchmarks_for(lang: str, condition: str) -> list:
    """[(benchmark key, stimulus root)] for a cell, mirroring what the neural cells of that condition are scored on."""
    if lang == "es":
        return list(SPANISH)
    if lang != "en":
        raise ValueError(f"no benchmarks listed for language {lang!r}")
    rendering = stimulus_condition(condition)
    if rendering == "baseline":
        return [MATCHED_V1] + BASELINE_TEST10M
    if rendering == "enrich_verbal_morphology":            # v1's enrichment items lost verb agreement; v2 fixed them
        return [MATCHED_V2, OWN_RATER[rendering]]
    if rendering in OWN_RATER:
        return [MATCHED_V1, OWN_RATER[rendering]]
    raise ValueError(f"no benchmarks listed for condition {condition!r}")


# ---- the cells prepared on 2026-12-08
STUDY2_BASE = ([f"pdrop2_{order}{pct}_base" for order in ("rand", "robbi", "robbianti")
                for pct in list(range(10, 100, 10)) + list(range(91, 100))] + ["pdrop2_all100_base"])     # 55
STUDY1 = ["impoverish_case", "lemmatize_verbs", "remove_expletive_sentences", "enrich_verbal_morphology"]

# name -> (conditions, end state only?)
WAVES = {
    "pdrop2-base": (STUDY2_BASE, True),
    "study1": (STUDY1, False),
}
