"""Download the UCI readmission data and turn it into a modelling cohort."""

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
CSV_PATH = RAW_DIR / "diabetic_data.csv"

# Patients who died or went to hospice cannot be readmitted, so counting them
# as negatives would teach the model the wrong thing.
TERMINAL_DISCHARGES = {11, 13, 14, 19, 20, 21}


def download(force=False):
    if CSV_PATH.exists() and not force:
        return CSV_PATH
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=180) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(RAW_DIR)
    return CSV_PATH


def load_cohort(verbose=True):
    """Return one row per hospital encounter with the binary label attached."""
    raw = pd.read_csv(download(), na_values="?", low_memory=False)
    n_start = len(raw)

    df = raw[~raw["discharge_disposition_id"].isin(TERMINAL_DISCHARGES)]
    n_alive = len(df)
    df = df[df["gender"].isin(["Male", "Female"])]
    df = df.sort_values("encounter_id").reset_index(drop=True)

    df["y"] = (df["readmitted"] == "<30").astype(int)

    # How many times this patient has already been through the door. Counting
    # *later* encounters instead would be the same arithmetic and would leak the
    # answer, so the cumulative count only ever looks backwards.
    df["prior_encounters"] = df.groupby("patient_nbr").cumcount()

    if verbose:
        print(f"encounters loaded          {n_start:>7,}")
        print(f"after removing death/hospice {n_alive:>5,}")
        print(f"final cohort               {len(df):>7,}")
        print(f"unique patients            {df['patient_nbr'].nunique():>7,}")
        print(f"30-day readmission rate    {df['y'].mean():>7.3f}")
    return df


def split_by_patient(df, test_size=0.2, seed=42):
    """Hold out whole patients, not individual encounters."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["patient_nbr"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def split_by_row(df, test_size=0.2, seed=42):
    """Naive row-level split. Only used to measure how much leakage it buys."""
    train_idx, test_idx = train_test_split(
        df.index, test_size=test_size, random_state=seed, stratify=df["y"]
    )
    return df.loc[train_idx].reset_index(drop=True), df.loc[test_idx].reset_index(drop=True)
