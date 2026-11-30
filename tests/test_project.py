"""Tests for patient leakage, feature inputs, and scoring boundaries."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from readmission.data import RAW_FEATURES, engineer_features, load_csv, patient_splits, training_cohort
from readmission.evaluation import evaluate, validation_threshold
from readmission.inference import batch_report, score_frame


class ConstantModel:
    def predict_proba(self, frame):
        return np.repeat([[0.75, 0.25]], len(frame), axis=0)


class ReadmissionTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parent.parent
        self.frame = load_csv(root / "samples" / "discharge_batch.csv")

    def test_splits_separate_repeated_patients(self):
        patients = pd.Series(np.repeat(np.arange(60), 2))
        labels = pd.Series(np.repeat(np.arange(60) % 2, 2))
        splits = patient_splits(labels, patients, seed=42)
        observed_rows = set()
        observed_patients = set()
        for indices in splits.values():
            self.assertEqual(labels.iloc[indices].nunique(), 2)
            current_patients = set(patients.iloc[indices])
            self.assertTrue(current_patients.isdisjoint(observed_patients))
            observed_patients.update(current_patients)
            observed_rows.update(indices)
        self.assertEqual(observed_rows, set(range(120)))

    def test_target_is_excluded_and_only_home_discharge_counts(self):
        self.frame["readmitted"] = ["<30", ">30", "NO", "<30"]
        self.frame["patient_nbr"] = ["1", "2", "3", "4"]
        self.frame["race"] = ["DEMO"] * 4
        features, labels, patients = training_cohort(self.frame)
        self.assertEqual(labels.tolist(), [1, 0, 0])
        self.assertEqual(patients.tolist(), ["1", "2", "3"])
        for name in ("patient_nbr", "encounter_id", "race", "readmitted"):
            self.assertNotIn(name, features.columns)

    def test_missing_counts_remain_unknown_and_invalid_values_fail(self):
        self.frame.loc[0, "number_emergency"] = "?"
        features = engineer_features(self.frame)
        self.assertTrue(pd.isna(features.loc[0, "prior_visits_total"]))
        self.assertEqual(features.loc[1, "prior_visits_total"], 12)
        self.assertEqual(features.loc[0, "max_glu_serum"], "None")
        for invalid in ("-1", "nonsense", "1.5"):
            self.frame.loc[0, "num_medications"] = invalid
            with self.assertRaisesRegex(ValueError, "num_medications"):
                engineer_features(self.frame)

    def test_score_preserves_input_order_and_skips_transfers(self):
        bundle = {"pipeline": ConstantModel(), "threshold": 0.2, "model_version": "demo"}
        scored, _ = score_frame(bundle, self.frame)
        self.assertEqual(scored["encounter_id"].tolist(), self.frame["encounter_id"].tolist())
        self.assertEqual(scored.loc[0, "readmission_risk"], 0.25)
        self.assertTrue(scored.loc[0, "review_flag"])
        self.assertEqual(scored.loc[3, "status"], "outside_home_discharge_cohort")
        self.assertTrue(pd.isna(scored.loc[3, "readmission_risk"]))
        self.assertTrue(pd.isna(scored.loc[3, "review_flag"]))

    def test_batch_without_eligible_rows_does_not_report_drift(self):
        bundle = {"model_version": "demo"}
        scored, features = score_frame(bundle, self.frame.iloc[3:])
        self.assertEqual(batch_report(bundle, scored, features)["status"], "no_eligible_encounters")

    def test_missing_input_column_and_duplicate_id_fail(self):
        bundle = {"pipeline": ConstantModel(), "threshold": 0.2, "model_version": "demo"}
        with self.assertRaisesRegex(ValueError, RAW_FEATURES[0]):
            score_frame(bundle, self.frame.drop(columns=[RAW_FEATURES[0]]))
        self.frame.loc[1, "encounter_id"] = self.frame.loc[0, "encounter_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            score_frame(bundle, self.frame)

    def test_threshold_is_reused_and_empty_review_queue_has_no_precision(self):
        threshold = validation_threshold([0.1, 0.3, 0.6, 0.8], review_fraction=0.25)
        metrics = evaluate([0, 1], [0.5, 0.7], threshold)
        self.assertEqual(threshold, 0.8)
        self.assertEqual(metrics["flagged_count"], 0)
        self.assertIsNone(metrics["flagged_precision"])
        self.assertEqual(metrics["flagged_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
