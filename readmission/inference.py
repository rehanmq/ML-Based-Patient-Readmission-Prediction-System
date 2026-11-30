"""Validate incoming encounters, score a batch, and compare it to validation data."""

from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from readmission.data import HOME_DISCHARGE, RAW_FEATURES, engineer_features, load_csv, require_columns, validate_ids
from readmission.train import BUNDLE_FORMAT, _cpu_distribution_installed


def load_bundle(path: Path) -> dict:
    # joblib can execute code when loading. Accept only trusted artifacts from training.
    bundle = joblib.load(path)
    if bundle["bundle_format"] != BUNDLE_FORMAT or tuple(bundle["raw_features"]) != RAW_FEATURES:
        raise ValueError("Model bundle does not match this application's feature schema.")
    expected = bundle["versions"]
    for name in ("scikit-learn", "pandas", "numpy", "joblib"):
        if version(name) != expected[name]:
            raise ValueError(f"Install the saved model's {name} version ({expected[name]}).")
    xgboost_package = "xgboost-cpu" if _cpu_distribution_installed() else "xgboost"
    if version(xgboost_package) != expected["xgboost"]:
        raise ValueError(f"Install the saved model's XGBoost version ({expected['xgboost']}).")
    return bundle


def score_frame(bundle: dict, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    require_columns(frame, ("encounter_id", *RAW_FEATURES))
    ids = validate_ids(frame["encounter_id"], "encounter_id", unique=True)
    eligible = frame["discharge_disposition_id"].astype(str).str.strip().isin(HOME_DISCHARGE)
    features = engineer_features(frame.loc[eligible])
    result = pd.DataFrame({
        "encounter_id": ids,
        "status": np.where(eligible, "scored", "outside_home_discharge_cohort"),
        "readmission_risk": np.nan,
        "review_flag": pd.Series(pd.NA, index=frame.index, dtype="boolean"),
        "model_version": bundle["model_version"],
        "scored_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    if not features.empty:
        scores = bundle["pipeline"].predict_proba(features)[:, 1]
        result.loc[eligible, "readmission_risk"] = scores
        result.loc[eligible, "review_flag"] = scores >= bundle["threshold"]
    return result, features


def score_file(bundle_path: Path, source: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    bundle = load_bundle(bundle_path)
    result, features = score_frame(bundle, load_csv(source))
    return bundle, result, features


def batch_report(bundle: dict, scored: pd.DataFrame, features: pd.DataFrame) -> dict:
    report = {
        "model_version": bundle["model_version"], "input_rows": len(scored),
        "scored_rows": len(features), "outside_cohort_rows": len(scored) - len(features),
    }
    if features.empty:
        return {**report, "status": "no_eligible_encounters"}
    reference = bundle["reference"]
    histogram = np.histogram(scored["readmission_risk"].dropna(), bins=np.linspace(0, 1, 11))[0]
    # Smoothing keeps PSI defined when one batch has an empty bucket.
    expected = np.asarray(reference["score_histogram"], dtype=float) + 0.5
    observed = histogram.astype(float) + 0.5
    expected /= expected.sum()
    observed /= observed.sum()
    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
    changes = {}
    for feature, fraction in features.isna().mean().items():
        baseline = reference["feature_missing_fraction"][feature]
        changes[feature] = {
            "validation_fraction": baseline, "batch_fraction": float(fraction),
            "change_percentage_points": float((fraction - baseline) * 100),
        }
    return {
        **report,
        "status": "small_batch" if len(features) < 100 else "compared_to_validation",
        "risk_score_psi_descriptive": psi,
        "flagged_fraction": float(scored["review_flag"].mean()),
        "validation_flagged_fraction": reference["flagged_fraction"],
        "feature_missingness": changes,
    }
