"""Turn raw encounter rows into a modelling table.

Most of the work here is collapsing high-cardinality clinical codes into
categories a clinician would recognise, plus a handful of per-day rates that
normalise for how long the patient stayed.
"""

import numpy as np
import pandas as pd

DRUGS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
# examide and citoglipton are dropped above: both are "No" for all 101,766 rows.

ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective", 4: "Newborn", 7: "Trauma"}

ADMISSION_SOURCE = {
    1: "Referral", 2: "Referral", 3: "Referral",
    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
    18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer",
    7: "EmergencyRoom",
    11: "Birth", 12: "Birth", 13: "Birth", 14: "Birth", 23: "Birth", 24: "Birth",
}

DISCHARGE = {
    1: "Home",
    6: "HomeHealth", 8: "HomeHealth",
    3: "NursingFacility", 4: "NursingFacility", 5: "NursingFacility",
    15: "NursingFacility", 24: "NursingFacility",
    2: "OtherInpatient", 9: "OtherInpatient", 10: "OtherInpatient",
    22: "OtherInpatient", 23: "OtherInpatient", 27: "OtherInpatient",
    28: "OtherInpatient", 29: "OtherInpatient", 30: "OtherInpatient",
    7: "AgainstAdvice",
    12: "Outpatient", 16: "Outpatient", 17: "Outpatient",
}

DIAGNOSIS_GROUPS = [
    "Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
    "Musculoskeletal", "Genitourinary", "Neoplasms", "Other",
]


def icd9_group(code):
    """Collapse an ICD-9 code into one of nine broad chapters.

    Follows the grouping used in Strack et al. (2014) so the buckets line up
    with how the dataset is usually reported.
    """
    if pd.isna(code):
        return "Missing"
    text = str(code).strip()
    if text.startswith("E"):
        return "Injury"
    if text.startswith("V"):
        return "Other"
    try:
        num = float(text)
    except ValueError:
        return "Other"
    if 250 <= num < 251:
        return "Diabetes"
    if (390 <= num < 460) or int(num) == 785:
        return "Circulatory"
    if (460 <= num < 520) or int(num) == 786:
        return "Respiratory"
    if (520 <= num < 580) or int(num) == 787:
        return "Digestive"
    if 800 <= num < 1000:
        return "Injury"
    if 710 <= num < 740:
        return "Musculoskeletal"
    if (580 <= num < 630) or int(num) == 788:
        return "Genitourinary"
    if 140 <= num < 240:
        return "Neoplasms"
    return "Other"


def age_midpoint(bucket):
    """'[70-80)' -> 75. The bins are uniform so the midpoint is a fair stand-in."""
    low = int(str(bucket).strip("[)").split("-")[0])
    return low + 5


class FeatureBuilder:
    """Builds the design matrix. Anything data-dependent is learned on train only."""

    numeric = [
        "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures",
        "num_medications", "number_diagnoses", "number_outpatient",
        "number_emergency", "number_inpatient", "prior_encounters",
        "prior_visits", "log_prior_inpatient",
        "emergency_share", "meds_per_day", "labs_per_day", "procedures_per_day",
        "n_drugs_active", "n_drugs_increased", "n_drugs_decreased",
        "n_distinct_diag_groups", "a1c_measured", "glucose_measured",
        "specialty_missing", "race_missing",
    ] + [f"has_{g.lower()}" for g in DIAGNOSIS_GROUPS]

    categorical = [
        "race", "gender", "admission_type", "admission_source", "discharge_to",
        "medical_specialty_grp", "diag_1_grp", "diag_2_grp", "diag_3_grp",
        "A1Cresult", "max_glu_serum", "insulin", "metformin", "change", "diabetesMed",
    ]

    def __init__(self, n_specialties=12):
        self.n_specialties = n_specialties
        self.specialties = None

    def fit(self, df):
        counts = df["medical_specialty"].value_counts()
        self.specialties = set(counts.head(self.n_specialties).index)
        return self

    def transform(self, df):
        if self.specialties is None:
            raise RuntimeError("call fit() before transform()")
        out = pd.DataFrame(index=df.index)

        out["age_years"] = df["age"].map(age_midpoint)
        for col in ["time_in_hospital", "num_lab_procedures", "num_procedures",
                    "num_medications", "number_diagnoses", "number_outpatient",
                    "number_emergency", "number_inpatient", "prior_encounters"]:
            out[col] = df[col]

        # Utilisation history. These three counts cover the year before admission
        # and are the strongest signal in the dataset, so it is worth giving the
        # model a few different views of them.
        out["prior_visits"] = (
            df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
        )
        out["log_prior_inpatient"] = np.log1p(df["number_inpatient"])
        out["emergency_share"] = df["number_emergency"] / (out["prior_visits"] + 1)

        days = df["time_in_hospital"].clip(lower=1)
        out["meds_per_day"] = df["num_medications"] / days
        out["labs_per_day"] = df["num_lab_procedures"] / days
        out["procedures_per_day"] = df["num_procedures"] / days

        drug_frame = df[DRUGS]
        out["n_drugs_active"] = (drug_frame != "No").sum(axis=1)
        out["n_drugs_increased"] = (drug_frame == "Up").sum(axis=1)
        out["n_drugs_decreased"] = (drug_frame == "Down").sum(axis=1)

        diag_groups = pd.DataFrame(
            {c: df[c].map(icd9_group) for c in ["diag_1", "diag_2", "diag_3"]},
            index=df.index,
        )
        out["n_distinct_diag_groups"] = diag_groups.nunique(axis=1)
        for group in DIAGNOSIS_GROUPS:
            out[f"has_{group.lower()}"] = (diag_groups == group).any(axis=1).astype(int)

        # A missing lab result means the test was never ordered, which is itself
        # a signal about how closely the patient was worked up.
        out["a1c_measured"] = df["A1Cresult"].notna().astype(int)
        out["glucose_measured"] = df["max_glu_serum"].notna().astype(int)
        out["specialty_missing"] = df["medical_specialty"].isna().astype(int)
        out["race_missing"] = df["race"].isna().astype(int)

        out["race"] = df["race"].fillna("Unknown")
        out["gender"] = df["gender"]
        out["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE).fillna("Unknown")
        out["admission_source"] = df["admission_source_id"].map(ADMISSION_SOURCE).fillna("Unknown")
        out["discharge_to"] = df["discharge_disposition_id"].map(DISCHARGE).fillna("Unknown")
        out["medical_specialty_grp"] = (
            df["medical_specialty"]
            .where(df["medical_specialty"].isin(self.specialties), "Other")
            .fillna("Missing")
        )
        for i in (1, 2, 3):
            out[f"diag_{i}_grp"] = diag_groups[f"diag_{i}"]
        out["A1Cresult"] = df["A1Cresult"].fillna("NotMeasured")
        out["max_glu_serum"] = df["max_glu_serum"].fillna("NotMeasured")
        for col in ["insulin", "metformin", "change", "diabetesMed"]:
            out[col] = df[col]

        return out[self.numeric + self.categorical]

    def fit_transform(self, df):
        return self.fit(df).transform(df)
