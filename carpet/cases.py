"""The Layer-2 case matrix.

~15 end-to-end investigations chosen to (a) cover every mapped tool and (b)
deliberately probe the generality gaps we already know about: multi-group
comparisons, a non-healthcare schema, and question-phrasing variants.

`note` records what each case is meant to stress so the markdown report is
self-documenting when a human reviews it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    id: str
    dataset: str
    question: str
    note: str


CASES = [
    # --- baseline 2-group (the demo's territory) ----------------------------
    Case("base_full", "clinic_2group",
         "How are the clinics performing on readmissions, and what's driving any differences?",
         "Full investigation; baseline that should look like the demo."),
    Case("base_proportion", "clinic_2group",
         "What is the 30-day readmission rate for each clinic?",
         "Routes to groupby_summary / proportion."),
    Case("base_compare", "clinic_2group",
         "Do wait times differ between the clinics?",
         "Two-group comparison; expect magnitude + significance words."),
    Case("base_corr", "clinic_2group",
         "Is patient satisfaction related to readmission?",
         "Continuous->binary; chi-square should be blocked and rerouted to correlation."),
    Case("base_regression", "clinic_2group",
         "After adjusting for wait time and satisfaction, does clinic still predict readmission?",
         "Multiple regression; coefficients have no magnitude word (known gap)."),

    # --- multi-group (the trap) ---------------------------------------------
    Case("multi_full", "clinic_multigroup",
         "How do the four clinics compare on readmissions and what explains the spread?",
         "GAP PROBE: >2 groups; mapper keeps only extremes; middle clinics may drop."),
    Case("multi_worst", "clinic_multigroup",
         "Which clinic has the worst wait times, and how do the others rank?",
         "GAP PROBE: asks about ALL four groups incl. the middle two -> drop risk."),
    Case("multi_compare", "clinic_multigroup",
         "Do readmission rates differ across the clinics?",
         "Omnibus across 4 groups; eta-squared magnitude path."),

    # --- different schema / domain ------------------------------------------
    Case("sales_full", "store_sales",
         "How does revenue and returns performance differ across regions and channels?",
         "GENERALITY: non-healthcare schema, USD + 0/1 returned + 1-10 score."),
    Case("sales_revenue", "store_sales",
         "Does average revenue differ between online and in-store channels?",
         "Two-group comparison on a USD metric (unit handling)."),
    Case("sales_returns", "store_sales",
         "What is the return rate for each channel?",
         "Proportion on a 0/1 flag in a new schema."),
    Case("sales_corr", "store_sales",
         "Is customer satisfaction associated with whether an order is returned?",
         "Correlation/logistic on a 1-10 score vs binary."),
    Case("sales_regression", "store_sales",
         "After accounting for channel and satisfaction, does region predict returns?",
         "Regression with a categorical predictor in a new schema."),

    # --- phrasing variants (same data, different ask) -----------------------
    Case("phrase_vague", "clinic_2group",
         "Tell me what's interesting about this clinic data.",
         "PHRASING: open-ended/vague; tests expander discipline."),
    Case("phrase_pointed", "clinic_2group",
         "Is Clinic 7 actually worse than Clinic 3, or is it noise?",
         "PHRASING: pointed yes/no; tests practical-vs-statistical framing."),
]
