"""Command-line entry point for the local workflow."""

import argparse
import json
import os
from pathlib import Path
from urllib.error import URLError

from readmission.data import download_dataset


def main():
    parser = argparse.ArgumentParser(description="ML-Based Patient Readmission Prediction System")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download", help="Download and verify the UCI dataset")
    download.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    training = sub.add_parser("train", help="Compare models and save the selected pipeline")
    training.add_argument("--data", type=Path, default=Path("data/raw/diabetic_data.csv"))
    training.add_argument("--output-dir", type=Path, default=Path("runs/readmission-v1"))
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--review-fraction", type=float, default=0.15)
    training.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    training.add_argument("--no-mlflow", action="store_true", help="Save local artifacts without MLflow tracking.")
    for name, help_text, default in (
        ("score", "Write a CSV with prediction scores and per-row status", "outputs/scores.csv"),
        ("monitor", "Write a JSON comparison of a batch with validation data", "outputs/batch-monitor.json"),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--model", type=Path, default=Path("runs/readmission-v1/model.joblib"))
        command.add_argument("--input", type=Path, default=Path("samples/discharge_batch.csv"))
        command.add_argument("--output", type=Path, default=Path(default))

    args = parser.parse_args()
    try:
        if args.command == "download":
            print(f"Verified dataset saved to {download_dataset(args.output_dir)}")
        elif args.command == "train":
            from readmission.train import train

            result = train(
                args.data, args.output_dir, seed=args.seed, review_fraction=args.review_fraction,
                tracking_uri=args.tracking_uri, track=not args.no_mlflow,
            )
            print(f"Saved {result['selected_model']} to {args.output_dir}")
            print(json.dumps(result["test"], indent=2))
        else:
            from readmission.inference import batch_report, score_file

            if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
                raise ValueError("The output path must differ from the input and model paths.")
            bundle, result, features = score_file(args.model, args.input)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.command == "score":
                result.to_csv(args.output, index=False, float_format="%.8f")
                print(f"Scored {len(features)} of {len(result)} encounters. Results: {args.output}")
            else:
                report = batch_report(bundle, result, features)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"Saved batch comparison to {args.output}")
    except (ValueError, OSError, URLError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
