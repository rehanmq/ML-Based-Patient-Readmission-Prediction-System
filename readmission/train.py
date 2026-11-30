"""Compare models on patient-separated data and save one inference bundle."""

from contextlib import nullcontext
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from readmission.data import (
    ENGINEERED_CATEGORICAL, ENGINEERED_NUMERIC, HOME_DISCHARGE,
    RAW_FEATURES, load_csv, patient_splits, training_cohort,
)
from readmission.evaluation import calibration_bins, evaluate, validation_threshold

BUNDLE_FORMAT = 1


def candidates(seed: int):
    yield "logistic_regression", LogisticRegression(max_iter=1000, random_state=seed)
    for depth, estimators in ((3, 150), (5, 250), (7, 250)):
        yield f"xgboost_depth_{depth}", XGBClassifier(
            n_estimators=estimators, max_depth=depth, learning_rate=0.05,
            min_child_weight=5, subsample=0.85, colsample_bytree=0.85,
            tree_method="hist", eval_metric="logloss", n_jobs=2, random_state=seed,
        )


def make_pipeline(estimator) -> Pipeline:
    columns = ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]), list(ENGINEERED_NUMERIC)),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="MISSING", keep_empty_features=True)),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), list(ENGINEERED_CATEGORICAL)),
    ])
    return Pipeline([("preprocess", columns), ("classifier", estimator)])


def split_info(y, patients, splits):
    return {
        split: {
            "patients": int(patients.iloc[indices].nunique()),
            "encounters": len(indices),
            "positive_rate": float(y.iloc[indices].mean()),
        }
        for split, indices in splits.items()
    }


def log_metrics(tracker, prefix: str, metrics: dict) -> None:
    if tracker:
        tracker.log_metrics({f"{prefix}_{key}": value for key, value in metrics.items() if value is not None})


def train(
    data: Path,
    output: Path,
    *,
    tracking_uri: str = "sqlite:///mlflow.db",
    track: bool = True,
    seed: int = 42,
    review_fraction: float = 0.15,
) -> dict:
    if output.exists():
        raise ValueError("Output directory already exists. Choose a new directory for this run.")
    if not 0 < review_fraction < 1:
        raise ValueError("Review fraction must be between zero and one.")
    with data.open("rb") as source:
        fingerprint = file_digest(source, "sha256").hexdigest()
    raw = load_csv(data)
    features, y, patients = training_cohort(raw)
    split = patient_splits(y, patients, seed)
    train_idx, valid_idx, test_idx = (split[key] for key in ("train", "validation", "test"))
    versions = {name: version(name) for name in ("scikit-learn", "pandas", "numpy", "joblib")}
    versions["xgboost"] = (
        version("xgboost-cpu") if _cpu_distribution_installed() else version("xgboost")
    )

    tracker = None
    if track:
        import mlflow

        tracker = mlflow
        tracker.set_tracking_uri(tracking_uri)
        tracker.set_experiment("patient-readmission-prediction")
        versions["mlflow"] = version("mlflow")

    model_version = uuid4().hex[:12]
    training_time = datetime.now(timezone.utc).isoformat()
    candidate_results = {}
    best = None
    run = tracker.start_run(run_name=f"train-{model_version}") if tracker else nullcontext()
    output.parent.mkdir(parents=True, exist_ok=True)
    with run as parent_run, TemporaryDirectory(dir=output.parent, prefix=".readmission-") as temporary:
        run_id = parent_run.info.run_id if tracker else None
        staged = Path(temporary) / "artifacts"
        staged.mkdir()
        if tracker:
            tracker.log_params({
                "seed": seed, "review_fraction": review_fraction, "source_sha256": fingerprint,
                "cohort": "home_discharge_1_6_8", "model_version": model_version,
            })
        for name, estimator in candidates(seed):
            pipeline = make_pipeline(estimator)
            pipeline.fit(features.iloc[train_idx], y.iloc[train_idx])
            scores = pipeline.predict_proba(features.iloc[valid_idx])[:, 1]
            threshold = validation_threshold(scores, review_fraction)
            metrics = evaluate(y.iloc[valid_idx], scores, threshold)
            candidate_results[name] = metrics
            if tracker:
                with tracker.start_run(run_name=name, nested=True):
                    tracker.log_params({
                        key: str(value) for key, value in estimator.get_params().items()
                        if value is not None
                    })
                    tracker.log_param("threshold", threshold)
                    log_metrics(tracker, "validation", metrics)
            if best is None or metrics["average_precision"] > best[0]:
                best = (metrics["average_precision"], name, pipeline, threshold, scores)

        _, name, selected_model, threshold, validation_scores = best
        test_scores = selected_model.predict_proba(features.iloc[test_idx])[:, 1]
        report = {
            "model_version": model_version,
            "trained_at_utc": training_time,
            "mlflow_run_id": run_id,
            "source_sha256": fingerprint,
            "source_encounters": int(len(raw)),
            "eligible_encounters": int(len(features)),
            "eligible_patients": int(patients.nunique()),
            "split": split_info(y, patients, split),
            "seed": seed,
            "selected_model": name,
            "selection_metric": "validation_average_precision",
            "review_fraction_target_on_validation": review_fraction,
            "threshold_from_validation": threshold,
            "validation_candidates": candidate_results,
            "test": evaluate(y.iloc[test_idx], test_scores, threshold),
            "test_calibration": calibration_bins(y.iloc[test_idx], test_scores),
            "constant_baseline_test_brier": float(np.mean((y.iloc[test_idx] - y.iloc[train_idx].mean()) ** 2)),
            "versions": versions,
        }
        bundle = {
            "bundle_format": BUNDLE_FORMAT, "model_version": model_version,
            "selected_model": name, "pipeline": selected_model, "threshold": threshold,
            "versions": versions, "raw_features": RAW_FEATURES,
            "home_discharge_codes": sorted(HOME_DISCHARGE),
            "mlflow_run_id": run_id,
            "reference": {
                "feature_missing_fraction": {
                    feature: float(features.iloc[valid_idx][feature].isna().mean())
                    for feature in features
                },
                "score_histogram": np.histogram(validation_scores, bins=np.linspace(0, 1, 11))[0].tolist(),
                "flagged_fraction": float((validation_scores >= threshold).mean()),
            },
        }
        joblib.dump(bundle, staged / "model.joblib", compress=3)
        (staged / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if tracker:
            tracker.log_param("selected_model", name)
            tracker.log_param("review_threshold", threshold)
            log_metrics(tracker, "test", report["test"])
            tracker.log_artifacts(str(staged))
        # Publish the pair together, once training and the requested tracking write finish.
        staged.rename(output)
    return report


def _cpu_distribution_installed() -> bool:
    from importlib.metadata import PackageNotFoundError

    try:
        version("xgboost-cpu")
    except PackageNotFoundError:
        return False
    return True
