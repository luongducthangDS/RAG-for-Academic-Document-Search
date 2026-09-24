from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    RAGAS_DETAILS_PATH,
    RAGAS_ERROR_ANALYSIS_CSV_PATH,
    RAGAS_ERROR_ANALYSIS_MD_PATH,
    RAGAS_SAMPLES_PATH,
)
from pipelines.evaluation import (
    build_error_analysis_dataframe,
    load_jsonl_records,
    save_error_analysis_reports,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build qualitative error analysis from RAGAS outputs.")
    parser.add_argument("--samples", type=Path, default=RAGAS_SAMPLES_PATH)
    parser.add_argument("--details", type=Path, default=RAGAS_DETAILS_PATH)
    parser.add_argument("--csv-out", type=Path, default=RAGAS_ERROR_ANALYSIS_CSV_PATH)
    parser.add_argument("--md-out", type=Path, default=RAGAS_ERROR_ANALYSIS_MD_PATH)
    parser.add_argument("--limit-per-type", type=int, default=3)
    args = parser.parse_args()

    if not args.samples.exists():
        raise SystemExit(f"Missing samples file: {args.samples}")
    if not args.details.exists():
        raise SystemExit(f"Missing details file: {args.details}")

    sample_records = load_jsonl_records(args.samples)
    details_df = pd.read_csv(args.details)
    analysis_df = build_error_analysis_dataframe(sample_records, details_df)
    save_error_analysis_reports(
        analysis_df=analysis_df,
        csv_path=args.csv_out,
        markdown_path=args.md_out,
        limit_per_type=args.limit_per_type,
    )

    error_count = int((analysis_df["is_error"] == True).sum()) if not analysis_df.empty else 0
    print("Error analysis completed.")
    print(f"  Samples analysed : {len(analysis_df.index)}")
    print(f"  Error samples    : {error_count}")
    print(f"  CSV report       : {args.csv_out}")
    print(f"  Markdown report  : {args.md_out}")


if __name__ == "__main__":
    main()
