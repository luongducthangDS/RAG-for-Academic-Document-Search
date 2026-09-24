from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import (
    CHROMA_DIR,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_QUESTIONS_PATH,
    RAGAS_DETAILS_PATH,
    RAGAS_ERROR_ANALYSIS_CSV_PATH,
    RAGAS_ERROR_ANALYSIS_MD_PATH,
    RAGAS_SAMPLES_PATH,
)
from pipelines.evaluation import (
    build_error_analysis_dataframe,
    build_qualitative_samples,
    load_jsonl_records,
    save_ragas_reports,
    save_error_analysis_reports,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build qualitative error analysis from chatbot outputs.")
    parser.add_argument("--samples", type=Path, default=RAGAS_SAMPLES_PATH)
    parser.add_argument("--details", type=Path, default=RAGAS_DETAILS_PATH)
    parser.add_argument("--csv-out", type=Path, default=RAGAS_ERROR_ANALYSIS_CSV_PATH)
    parser.add_argument("--md-out", type=Path, default=RAGAS_ERROR_ANALYSIS_MD_PATH)
    parser.add_argument("--limit-per-type", type=int, default=3)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--db-dir", type=Path, default=CHROMA_DIR)
    parser.add_argument("--backend", choices=["gemini", "local"], default="local")
    parser.add_argument(
        "--api-key",
        action="append",
        dest="api_keys",
        default=None,
        help="Gemini API key. Repeat this flag to provide multiple keys when using --backend gemini.",
    )
    parser.add_argument("--gemini-model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--regenerate-samples",
        action="store_true",
        help="Force regenerate chatbot outputs from the question set before analysis.",
    )
    args = parser.parse_args()

    should_generate_samples = args.regenerate_samples or not args.samples.exists()
    if should_generate_samples:
        try:
            raw_records = build_qualitative_samples(
                questions_path=args.questions,
                db_directory=args.db_dir,
                top_k=args.top_k,
                answer_backend=args.backend,
                gemini_api_key=args.api_keys,
                gemini_model=args.gemini_model,
                limit=args.limit,
            )
        except Exception as exc:
            raise SystemExit(f"Failed to prepare qualitative samples: {exc}") from exc
        save_ragas_reports(
            raw_records=raw_records,
            details_df=pd.DataFrame(),
            samples_path=args.samples,
            details_path=args.details,
            summary_path=args.details.with_name("ragas_evaluation_summary.csv"),
        )
        print(f"Prepared {len(raw_records)} chatbot samples at {args.samples}.")

    if not args.samples.exists():
        raise SystemExit(f"Missing samples file: {args.samples}")

    sample_records = load_jsonl_records(args.samples)
    if args.details.exists():
        try:
            details_df = pd.read_csv(args.details)
        except EmptyDataError:
            details_df = pd.DataFrame()
    else:
        details_df = pd.DataFrame()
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
