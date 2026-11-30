# AWS integration plan

The local CLI is the starting point. Run and validate it locally before connecting it to AWS.

| Local component | AWS migration |
| --- | --- |
| Input CSV and fictional scoring file | Private S3 input prefixes |
| Local training command | SageMaker Processing job in a pinned CPU container |
| Model bundle and evaluation report | Versioned S3 output paths per training run |
| Local batch scoring and monitoring | Separate SageMaker Processing job with model and batch inputs |
| Local MLflow SQLite store | Configure an approved remote MLflow tracking service when ready |
| Manual command sequence | SageMaker Pipelines orchestration after validating each job |

## First cloud milestone

1. Start with the pinned Python 3.12 environment. Build a CPU container and publish it to an ECR repository in the workspace region.
2. Create a private S3 bucket or approved prefixes for input data, runs, and scoring outputs. Configure encryption, block public access, and give the SageMaker execution role access only to the required locations.
3. Make the data available to the training container through a Processing input. Invoke `python -m readmission train --data <local-input-csv> --output-dir <local-job-output>/run --no-mlflow`. Configure the Processing job to copy the output directory to S3. The output directory passed as `--output-dir` should be new for the run.
4. Run a second Processing job with the trusted model artifact and a fictional batch as inputs. Invoke `score` and `monitor` and persist both outputs. Use matching runtime and library versions.
5. Compare cloud results with the local benchmark and verify input/output access, logging, and error behavior. Add job orchestration and remote experiment tracking after the two jobs are repeatable.

SageMaker Batch Transform is an optional later step. It needs a compatible inference container with the required SageMaker serving contract. The existing CLI expects a local CSV file and does not implement that contract.

For a project demo, use the public UCI dataset for offline analysis and the fictional scoring records. Do not copy patient records or identifiers into CloudWatch logs. The repository does not establish clinical validity or HIPAA compliance.

References: [SageMaker Batch Transform](https://docs.aws.amazon.com/sagemaker/latest/dg/batch-transform.html), [SageMaker Processing](https://docs.aws.amazon.com/sagemaker/latest/dg/processing-job.html), [MLflow Tracking](https://mlflow.org/docs/latest/tracking/tracking-api/).
