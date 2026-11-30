# ML-Based Patient Readmission Prediction System

A reproducible Python project that estimates whether a diabetes-related hospital encounter is followed by a recorded readmission within 30 days. It demonstrates feature engineering, model comparison, MLflow experiment tracking, batch scoring, and monitoring for a retrospective portfolio study.

## Run locally

Use Python 3.12. Open Terminal in the extracted project folder.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m readmission download
python -m readmission train
python -m readmission score
python -m readmission monitor
```

Dependency installation and dataset download require internet access. The model runs on a CPU. The scoring command uses the fictional batch in `samples/discharge_batch.csv`. It scores three sample encounters and returns a status and blank score for the transfer entry.

| Output | What it contains |
| --- | --- |
| `runs/readmission-v1/model.joblib` | Fitted preprocessing pipeline, classifier, threshold, and model version |
| `runs/readmission-v1/metrics.json` | Cohort, data fingerprint, validation comparison, held-out metrics, and calibration bins |
| `outputs/scores.csv` | Per-encounter score, review flag, scoring status, model version, and UTC timestamp |
| `outputs/batch-monitor.json` | Missingness changes, score distribution shift (PSI), and percentage flagged |
| `mlflow.db` and `mlruns/` | Experiment metadata and tracked artifacts |

Open the experiment UI with `mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000`. Visit http://127.0.0.1:5000. The parent run contains the selected model's test metrics and artifacts. Four child runs contain candidate parameters and validation metrics. Train with `--output-dir runs/readmission-v2` to run again. Use `--no-mlflow` only when local files are sufficient.

For a different model or scoring file, use `python -m readmission score --model <bundle.joblib> --input <batch.csv> --output <scores.csv>`. Use the sample headers as the input contract. Accept model artifacts only from trusted training runs, and match the saved model's library versions.

## How training and evaluation work

1. **Define the outcome.** Use the dataset's `<30` label as positive. `>30` and `NO` are negative. Restrict the cohort to home-discharge codes 1, 6, and 8 from the dataset's mapping file.
2. **Build features available at discharge.** Use historical utilization counts, length of stay, broad diagnosis groups, labs, and medication information. Patient and encounter IDs, the outcome label, race, and sex are excluded from the feature list.
3. **Split by patient.** Use five stratified group folds combined into approximately 60% training, 20% validation, and 20% test. The preprocessor learns transformations on training data only.
4. **Select on validation.** Compare logistic regression and three XGBoost configurations by average precision. Use the validation scores to set a threshold targeting review of roughly 15% of encounters. Ties and distribution shifts can change the realized review rate.
5. **Report the selected model on the test split.** Measure average precision (a summary of the precision–recall curve), ROC-AUC, Brier score, observed versus predicted rates by score bin, precision and recall at the fixed threshold, and queue size. Brier score and the bins assess calibration. The pipeline does not fit a separate calibrator.
6. **Check each scoring batch.** Compare missing feature rates and model score distributions against validation data. The PSI value is descriptive and marked as a small-batch comparison below 100 scored rows. Performance monitoring needs observed outcomes after the readmission window, so the supplied monitoring report checks distribution and input quality only.

See [the verification record](docs/verification.md) for the actual run and [the AWS plan](docs/aws-integration.md) for the later migration.

## Data source and limits

[UCI Diabetes 130-US Hospitals, 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), Clore, Cios, DeShazo, and Strack (2014), DOI [10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0. The downloader checks the archive checksum and extracts the two expected CSVs. The source data and trained artifacts are excluded from this repository.

This is a historical inpatient cohort and a patient-separated retrospective benchmark. The public CSV lacks discharge dates for a prospective time split. Labels describe recorded readmissions and may miss admissions outside the source system. Use the scores only for portfolio demonstrations.

## Run checks and publish the source

```bash
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs these checks on pushes and pull requests. To populate an existing repository that already has a README, clone it, copy the extracted project's contents into that clone including `.gitignore` and `.github/`, then commit and push. Leave `data/`, `runs/`, `outputs/`, `.venv/`, and tracking files untracked.
