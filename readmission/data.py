"""Download the source data, define the cohort, and build reproducible features."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

UCI_URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
UCI_ZIP_SHA256 = "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"
HOME_DISCHARGE = {"1", "6", "8"}
NUMERIC = (
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
)
RAW_CATEGORICAL = (
    "age", "admission_type_id", "admission_source_id", "discharge_disposition_id",
    "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult", "insulin", "change", "diabetesMed",
)
RAW_FEATURES = (*NUMERIC, *RAW_CATEGORICAL)
ENGINEERED_NUMERIC = (*NUMERIC, "prior_visits_total")
ENGINEERED_CATEGORICAL = tuple(
    f"{column}_group" if column in ("diag_1", "diag_2", "diag_3") else column
    for column in RAW_CATEGORICAL
)
MISSING = {"", "?"}


def download_dataset(destination: Path) -> Path:
    """Download a fixed source snapshot and extract only the two expected files."""
    with urlopen(UCI_URL, timeout=30) as response:
        archive = response.read(10 * 1024 * 1024 + 1)
    if sha256(archive).hexdigest() != UCI_ZIP_SHA256:
        raise ValueError("UCI archive checksum changed. Verify the source before using it.")
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(BytesIO(archive)) as source:
        for name in ("diabetic_data.csv", "IDS_mapping.csv"):
            (destination / name).write_bytes(source.read(name))
    return destination / "diabetic_data.csv"


def load_csv(path: Path) -> pd.DataFrame:
    # Read identifiers as strings and preserve the source's literal "None" lab category.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError("The CSV contains no rows.")
    return frame


def require_columns(frame: pd.DataFrame, columns) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))


def validate_ids(values: pd.Series, name: str, *, unique=False) -> pd.Series:
    ids = values.astype(str).str.strip()
    if ids.isin(MISSING).any() or (unique and ids.duplicated().any()):
        expectation = "present and unique" if unique else "present"
        raise ValueError(f"{name} must be {expectation} for every encounter.")
    return ids


def diagnosis_group(value):
    """Group ICD-9 diagnosis codes by broad ranges for this dataset."""
    if pd.isna(value):
        return np.nan
    if value.startswith(("E", "V")):
        return "supplemental"
    try:
        code = int(value.split(".")[0])
    except ValueError:
        return "other"
    if code == 250:
        return "diabetes"
    for low, high, label in (
        (390, 459, "circulatory"), (460, 519, "respiratory"), (520, 579, "digestive"),
        (580, 629, "genitourinary"), (710, 739, "musculoskeletal"),
        (800, 999, "injury"), (140, 239, "neoplasm"),
    ):
        if low <= code <= high:
            return label
    return {785: "circulatory", 786: "respiratory", 787: "digestive", 788: "genitourinary"}.get(code, "other")


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Use the same discharge-time feature definitions for training and scoring."""
    require_columns(frame, RAW_FEATURES)
    features = pd.DataFrame(index=frame.index)
    for name in NUMERIC:
        raw = frame[name].astype(str).str.strip()
        known = ~raw.isin(MISSING)
        numeric = pd.to_numeric(raw.where(known), errors="coerce")
        invalid = known & (~np.isfinite(numeric) | (numeric < 0) | (numeric % 1 != 0))
        if invalid.any():
            raise ValueError(f"{name} must contain nonnegative integers or missing values.")
        features[name] = numeric
    # Unknown component counts leave the aggregate unknown, rather than treating them as zero.
    features["prior_visits_total"] = features[
        ["number_outpatient", "number_emergency", "number_inpatient"]
    ].sum(axis=1, min_count=3)
    for name in RAW_CATEGORICAL:
        raw = frame[name].astype(str).str.strip()
        clean = raw.mask(raw.isin(MISSING), np.nan).astype(object)
        if name in ("diag_1", "diag_2", "diag_3"):
            features[f"{name}_group"] = clean.map(diagnosis_group)
        else:
            features[name] = clean
    return features


def training_cohort(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    require_columns(frame, ("encounter_id", "patient_nbr", "readmitted", *RAW_FEATURES))
    validate_ids(frame["encounter_id"], "encounter_id", unique=True)
    cohort = frame.loc[frame["discharge_disposition_id"].str.strip().isin(HOME_DISCHARGE)].copy()
    labels = cohort["readmitted"].str.strip()
    if cohort.empty or not labels.isin(("<30", ">30", "NO")).all():
        raise ValueError("Training requires eligible home discharges and valid UCI readmission labels.")
    patients = validate_ids(cohort["patient_nbr"], "patient_nbr")
    return engineer_features(cohort), labels.eq("<30").astype(int), patients


def patient_splits(y: pd.Series, patients: pd.Series, seed: int) -> dict[str, np.ndarray]:
    """Keep encounters from one patient together, with approximate class balance."""
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [held_out for _, held_out in splitter.split(np.zeros(len(y)), y, groups=patients)]
    result = {"train": np.concatenate(folds[:3]), "validation": folds[3], "test": folds[4]}
    seen = set()
    for indices in result.values():
        members = set(patients.iloc[indices])
        if seen.intersection(members) or y.iloc[indices].nunique() != 2:
            raise ValueError("Each split must contain distinct patients and both readmission classes.")
        seen.update(members)
    return result
