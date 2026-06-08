from __future__ import annotations

import argparse
import json
from pathlib import Path

from .inference import predict_risk_records, read_tabular_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-record loan decision-support review.")
    parser.add_argument("--input", required=True, help="Path to a JSON/CSV/XLSX/XLS file containing one record.")
    parser.add_argument("--row-index", type=int, default=0, help="Row index to score when the file contains multiple rows.")
    args = parser.parse_args()

    input_path = Path(args.input)
    input_df = read_tabular_file(input_path)
    if input_df.empty:
        raise SystemExit("The input file is empty.")
    if args.row_index < 0 or args.row_index >= len(input_df):
        raise SystemExit(f"Row index {args.row_index} is out of range for {len(input_df)} rows.")

    single_df = input_df.iloc[[args.row_index]].copy()
    result_df = predict_risk_records(single_df)
    print(json.dumps(result_df.iloc[0].to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main()
