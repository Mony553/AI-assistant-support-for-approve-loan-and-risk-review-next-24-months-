from __future__ import annotations

import argparse
from pathlib import Path

from .inference import load_risk_artifacts, predict_risk_records, read_tabular_file, validate_batch_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch loan decision-support review with schema validation.")
    parser.add_argument("--input", required=True, help="Path to the input CSV/XLSX/XLS file.")
    parser.add_argument("--output", required=True, help="Path to the output CSV file.")
    args = parser.parse_args()

    input_df = read_tabular_file(args.input)
    _, _, schema_metadata = load_risk_artifacts()
    validated_df, report = validate_batch_schema(input_df, schema_metadata.get("batch_schema_fields"))

    if report["errors"]:
        raise SystemExit("Batch validation failed:\n- " + "\n- ".join(report["errors"]))

    result_df = predict_risk_records(validated_df)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False)
    print(f"Saved {len(result_df):,} loan decision-support results to {output_path}")
    if report["warnings"]:
        print("Warnings:")
        for warning in report["warnings"]:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
