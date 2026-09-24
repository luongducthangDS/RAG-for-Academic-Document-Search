from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


METRIC_COLUMNS = [
    "context_precision",
    "context_recall",
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
]


def load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        result = float(value)
        if pd.isna(result):
            return None
        return result
    except Exception:
        return None


def _contains_no_answer_signal(text: str) -> bool:
    lowered = (text or "").lower()
    return any(
        token in lowered
        for token in (
            "khong tim thay",
            "chua de cap",
            "khong co du lieu",
            "khong co thong tin",
            "xin loi",
        )
    )


def classify_error_case(row: dict[str, Any]) -> tuple[str, str]:
    context_precision = _safe_float(row.get("context_precision"))
    context_recall = _safe_float(row.get("context_recall"))
    faithfulness = _safe_float(row.get("faithfulness"))
    answer_relevancy = _safe_float(row.get("answer_relevancy"))
    answer_correctness = _safe_float(row.get("answer_correctness"))
    retrieved_count = int(row.get("retrieved_context_count") or 0)
    reference_count = int(row.get("reference_context_count") or 0)
    overlap_count = int(row.get("reference_overlap_count") or 0)
    response = str(row.get("response", "") or "")

    if retrieved_count == 0:
        return "no_retrieval", "He thong khong truy xuat duoc bat ky context nao."

    if reference_count > 0 and overlap_count == 0:
        return "retrieval_miss", "Context truy xuat khong giao voi context tham chieu."

    if context_recall is not None and context_recall < 0.35:
        return "insufficient_context", "Context truy xuat chua bao phu du thong tin can thiet."

    if context_precision is not None and context_precision < 0.5:
        return "noisy_retrieval", "Tap context co nhieu doan it lien quan den cau hoi."

    if faithfulness is not None and faithfulness < 0.5:
        return "hallucination", "Cau tra loi co dau hieu suy dien vuot qua context."

    if answer_correctness is not None and answer_correctness < 0.5:
        if _contains_no_answer_signal(response):
            return "overly_cautious_answer", "Mo hinh tra loi qua than trong du co context lien quan."
        return "incorrect_answer", "Cau tra loi khong khop voi dap an tham chieu."

    if answer_relevancy is not None and answer_relevancy < 0.5:
        return "off_target_answer", "Cau tra loi lech trong tam so voi cau hoi."

    if answer_correctness is not None and answer_correctness < 0.75:
        return "partial_answer", "Cau tra loi dung mot phan nhung chua day du."

    return "pass", "Mau dat nguong chat luong toi thieu."


def build_error_analysis_dataframe(
    samples_records: list[dict[str, Any]],
    details_df: pd.DataFrame,
) -> pd.DataFrame:
    merged_rows: list[dict[str, Any]] = []

    for index, sample in enumerate(samples_records):
        detail_row = details_df.iloc[index].to_dict() if index < len(details_df.index) else {}

        retrieved_contexts = sample.get("retrieved_contexts", []) or []
        reference_contexts = sample.get("reference_contexts", []) or []
        retrieved_ids = sample.get("retrieved_context_ids", []) or []
        reference_ids = sample.get("reference_context_ids", []) or []
        overlap_ids = sorted(set(map(str, retrieved_ids)).intersection(map(str, reference_ids)))

        row: dict[str, Any] = {
            "sample_index": index,
            "stt": sample.get("stt"),
            "chu_de": sample.get("chu_de", ""),
            "user_input": sample.get("user_input", ""),
            "response": sample.get("response", ""),
            "reference": sample.get("reference", ""),
            "sources": " | ".join(sample.get("sources", []) or []),
            "retrieved_context_count": len(retrieved_contexts),
            "reference_context_count": len(reference_contexts),
            "reference_overlap_count": len(overlap_ids),
            "retrieved_context_ids": " | ".join(map(str, retrieved_ids)),
            "reference_context_ids": " | ".join(map(str, reference_ids)),
            "overlap_context_ids": " | ".join(overlap_ids),
        }

        for metric_name in METRIC_COLUMNS:
            row[metric_name] = detail_row.get(metric_name)

        error_type, error_reason = classify_error_case(row)
        row["error_type"] = error_type
        row["error_reason"] = error_reason
        row["is_error"] = error_type != "pass"
        merged_rows.append(row)

    return pd.DataFrame(merged_rows)


def _format_metric(value: Any) -> str:
    numeric = _safe_float(value)
    if numeric is None:
        return "NA"
    return f"{numeric:.3f}"


def render_error_analysis_markdown(analysis_df: pd.DataFrame, limit_per_type: int = 3) -> str:
    total = len(analysis_df.index)
    error_df = analysis_df[analysis_df["is_error"] == True].copy()
    error_count = len(error_df.index)

    lines: list[str] = []
    lines.append("# RAG Error Analysis")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append(f"- Total samples: {total}")
    lines.append(f"- Error samples: {error_count}")
    lines.append(f"- Pass samples: {total - error_count}")
    lines.append("")

    if error_count == 0:
        lines.append("Khong phat hien mau loi theo bo quy tac hien tai.")
        return "\n".join(lines)

    counts = (
        error_df.groupby("error_type")
        .size()
        .reset_index(name="count")
        .sort_values(["count", "error_type"], ascending=[False, True])
    )

    lines.append("## Error Distribution")
    lines.append("")
    for row in counts.to_dict(orient="records"):
        lines.append(f"- {row['error_type']}: {row['count']}")
    lines.append("")

    lines.append("## Representative Cases")
    lines.append("")
    for error_type in counts["error_type"].tolist():
        lines.append(f"### {error_type}")
        lines.append("")
        subset = error_df[error_df["error_type"] == error_type].head(limit_per_type)
        for _, case in subset.iterrows():
            lines.append(f"- Question: {case['user_input']}")
            lines.append(f"  Topic: {case['chu_de']}")
            lines.append(f"  Reason: {case['error_reason']}")
            lines.append(
                "  Metrics: "
                f"precision={_format_metric(case.get('context_precision'))}, "
                f"recall={_format_metric(case.get('context_recall'))}, "
                f"faithfulness={_format_metric(case.get('faithfulness'))}, "
                f"relevancy={_format_metric(case.get('answer_relevancy'))}, "
                f"correctness={_format_metric(case.get('answer_correctness'))}"
            )
            lines.append(f"  Sources: {case['sources'] or 'NA'}")
            lines.append(f"  Response: {case['response']}")
            lines.append(f"  Reference: {case['reference']}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def save_error_analysis_reports(
    analysis_df: pd.DataFrame,
    csv_path: str | Path,
    markdown_path: str | Path,
    limit_per_type: int = 3,
) -> None:
    csv_path = Path(csv_path)
    markdown_path = Path(markdown_path)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    analysis_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    markdown_path.write_text(
        render_error_analysis_markdown(analysis_df, limit_per_type=limit_per_type),
        encoding="utf-8",
    )
