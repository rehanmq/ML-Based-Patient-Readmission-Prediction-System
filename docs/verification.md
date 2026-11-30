# Local verification

The Python 3.12 workflow ran on CPU with the public UCI dataset and seed 42. The archive supplied 101,766 encounters. Filtering to the three home-discharge codes retained 73,244 encounters from 54,932 patients.

| Split | Encounters | Distinct patients |
| --- | ---: | ---: |
| Train | 43,945 | 32,944 |
| Validation | 14,648 | 11,010 |
| Test | 14,651 | 10,978 |

The splits were disjoint by patient. Logistic regression reached 0.190 validation average precision. The three XGBoost configurations reached 0.199, 0.203, and 0.201. The depth-5 configuration was selected on validation average precision.

| Metric on held-out encounters | Result |
| --- | ---: |
| Readmission prevalence and no-skill average precision reference | 9.90% |
| Average precision | 0.217 |
| ROC-AUC | 0.673 |
| Brier score | 0.0848 |
| Brier score using the train prevalence as a constant prediction | 0.0892 |
| Encounters flagged at the validation threshold | 2,230 (15.2%) |
| Precision among flagged encounters | 22.3% |
| Recall among positive encounters | 34.3% |

The fictional CSV produced three scores and one `outside_home_discharge_cohort` status. The monitoring command returned `small_batch`. The MLflow experiment contained one completed parent run with the model and metrics artifacts and four completed candidate runs. All seven automated tests passed.

These results describe a historical cohort. The public CSV lacks discharge dates for a prospective evaluation. Treat the chosen threshold as a demo review-queue setting and the scores as retrospective model output.
