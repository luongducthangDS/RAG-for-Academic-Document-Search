from __future__ import annotations

import json
import re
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


def _normalize_text(text: Any) -> str:
    text = str(text or "").lower()
    replacements = {
        "đ": "d",
        "ă": "a",
        "â": "a",
        "ê": "e",
        "ô": "o",
        "ơ": "o",
        "ư": "u",
        "á": "a",
        "à": "a",
        "ả": "a",
        "ã": "a",
        "ạ": "a",
        "ắ": "a",
        "ằ": "a",
        "ẳ": "a",
        "ẵ": "a",
        "ặ": "a",
        "ấ": "a",
        "ầ": "a",
        "ẩ": "a",
        "ẫ": "a",
        "ậ": "a",
        "é": "e",
        "è": "e",
        "ẻ": "e",
        "ẽ": "e",
        "ẹ": "e",
        "ế": "e",
        "ề": "e",
        "ể": "e",
        "ễ": "e",
        "ệ": "e",
        "í": "i",
        "ì": "i",
        "ỉ": "i",
        "ĩ": "i",
        "ị": "i",
        "ó": "o",
        "ò": "o",
        "ỏ": "o",
        "õ": "o",
        "ọ": "o",
        "ố": "o",
        "ồ": "o",
        "ổ": "o",
        "ỗ": "o",
        "ộ": "o",
        "ớ": "o",
        "ờ": "o",
        "ở": "o",
        "ỡ": "o",
        "ợ": "o",
        "ú": "u",
        "ù": "u",
        "ủ": "u",
        "ũ": "u",
        "ụ": "u",
        "ứ": "u",
        "ừ": "u",
        "ử": "u",
        "ữ": "u",
        "ự": "u",
        "ý": "y",
        "ỳ": "y",
        "ỷ": "y",
        "ỹ": "y",
        "ỵ": "y",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _split_pipe_values(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [part.strip() for part in str(value or "").split("|") if part.strip()]


def _extract_source_names(values: list[str]) -> set[str]:
    names: set[str] = set()
    for value in values:
        match = re.match(r"(.+?)_chunk_\d+$", value)
        if match:
            names.add(match.group(1))
        else:
            names.add(value)
    return names


def _extract_question_doc_hints(text: str) -> set[str]:
    normalized = _normalize_text(text)
    hints: set[str] = set()
    mapping = {
        "qd-853": "qd-853",
        "qd 853": "qd-853",
        "qd-740": "qd-740",
        "qd 740": "qd-740",
        "qd-747": "qd-747",
        "qd 747": "qd-747",
        "qd-748": "qd-748",
        "qd 748": "qd-748",
        "qd-828": "qd-828",
        "qd 828": "qd-828",
        "qd-1228": "qd-1228",
        "qd 1228": "qd-1228",
        "qd-670": "qd670",
        "qd 670": "qd670",
    }
    for token, label in mapping.items():
        if token in normalized:
            hints.add(label)
    return hints


def _sources_match_hints(source_names: set[str], hints: set[str]) -> bool:
    if not hints:
        return True
    normalized_sources = {_normalize_text(name) for name in source_names}
    return any(any(hint in source for source in normalized_sources) for hint in hints)


def _contains_any(text: str, keywords: list[str]) -> bool:
    normalized = _normalize_text(text)
    return any(_normalize_text(keyword) in normalized for keyword in keywords)


def _contexts_text(contexts: list[str]) -> str:
    return " ".join(contexts or [])


def _is_wrong_document_family(
    question_text: str,
    retrieved_source_names: set[str],
    reference_source_names: set[str],
) -> bool:
    doc_hints = _extract_question_doc_hints(question_text)
    if doc_hints and not _sources_match_hints(retrieved_source_names, doc_hints):
        return True
    if reference_source_names and retrieved_source_names.isdisjoint(reference_source_names):
        return True
    return False


def _looks_like_process_question(question_text: str) -> bool:
    return _contains_any(
        question_text,
        ["gom bao nhieu buoc", "gom nhung buoc nao", "trinh tu thu tuc", "thu tuc xet", "quy trinh xet"],
    )


def _looks_like_score_band_question(question_text: str) -> bool:
    normalized = _normalize_text(question_text)
    return (
        ("toeic" in normalized and ("tuong duong" in normalized or "bao nhieu diem" in normalized))
        or "cefr" in normalized
        or re.search(r"\bb[12]\b", normalized) is not None
    )


def _looks_like_committee_question(question_text: str) -> bool:
    return _contains_any(question_text, ["hoi dong", "thanh phan"])


def _count_enumeration_signals(text: str) -> int:
    text = str(text or "")
    return len(re.findall(r"(\b\d+\.)|(\-\s)", text))


def _contains_score_band(text: str) -> bool:
    normalized = _normalize_text(text)
    return bool(re.search(r"\b\d{3}\s*[-–]\s*\d{3}\b", normalized))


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
    question = str(row.get("user_input", "") or "")
    reference = str(row.get("reference", "") or "")
    retrieved_context_ids = _split_pipe_values(row.get("retrieved_context_ids"))
    reference_context_ids = _split_pipe_values(row.get("reference_context_ids"))
    retrieved_source_names = _extract_source_names(retrieved_context_ids)
    reference_source_names = _extract_source_names(reference_context_ids)
    retrieved_context_text = str(row.get("_retrieved_context_text", "") or "")
    reference_context_text = str(row.get("_reference_context_text", "") or "")
    doc_family_mismatch = _is_wrong_document_family(question, retrieved_source_names, reference_source_names)

    if retrieved_count == 0:
        return "no_retrieval", "He thong khong truy xuat duoc bat ky context nao."

    if doc_family_mismatch:
        if _contains_no_answer_signal(response):
            return (
                "wrong_regulation_source",
                "Truy xuat sai van ban/nguon du lieu, dan den tu choi tra loi hoac bo sot thong tin.",
            )
        return (
            "wrong_regulation_source",
            "Truy xuat sai van ban/nguon du lieu so voi cau hoi hoac chunk tham chieu.",
        )

    if reference_count > 0 and overlap_count == 0:
        if _looks_like_committee_question(question) and _contains_any(response, ["suy doan", "gia dinh", "co the"]):
            return (
                "hallucination_after_retrieval_miss",
                "Khong truy xuat dung chunk tham chieu va cau tra loi suy doan sai thanh phan/chi tiet.",
            )
        if _contains_any(response, ["60%", "trong so"]) and _contains_any(question, ["hinh thuc danh gia", "co may hinh thuc"]):
            return (
                "factual_error_after_retrieval_miss",
                "Khong truy xuat dung chunk tham chieu va cau tra loi them chi tiet sai/thieu nhat quan.",
            )
        if _looks_like_process_question(question):
            return (
                "retrieval_miss_severe",
                "Khong truy xuat dung cum chunk quy trinh tham chieu, nen cau tra loi bi thieu nhieu buoc.",
            )
        if _looks_like_score_band_question(question) and not _contains_score_band(response):
            return (
                "off_target_answer",
                "Khong truy xuat dung bang quy doi tham chieu, cau tra loi lech trong tam cau hoi.",
            )
        if answer_correctness is not None and answer_correctness < 0.75:
            return "retrieval_miss_severe", "Context truy xuat khong giao voi context tham chieu va cau tra loi sai/khong day du."
        return "retrieval_miss_light", "Context truy xuat khong giao voi context tham chieu, nhung cau tra loi van gan dung noi dung."

    if reference_context_text and retrieved_context_text:
        ref_norm = _normalize_text(reference_context_text)
        ret_norm = _normalize_text(retrieved_context_text)
        if any(
            token in ref_norm and token not in ret_norm
            for token in ["dieu 6", "dieu 10", "phu luc 4c", "hoi dong cap khoa", "trinh tu thu tuc xet"]
        ) and answer_correctness is not None and answer_correctness < 0.75:
            return "retrieval_miss_partial", "Co truy xuat lien quan nhung chua cham dung muc/thanh phan tham chieu."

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

    if _looks_like_score_band_question(question) and _contains_score_band(reference) and not _contains_score_band(response):
        return "off_target_answer", "Cau hoi can dai diem/quy doi cu the, nhung cau tra loi khong tra dung dang thong tin."

    if _looks_like_process_question(question):
        reference_steps = max(_count_enumeration_signals(reference), _count_enumeration_signals(reference_context_text))
        response_steps = _count_enumeration_signals(response)
        if reference_steps >= 5 and response_steps <= 2:
            return "incomplete_answer", "Cau hoi quy trinh can nhieu buoc, nhung cau tra loi bo sot phan lon noi dung."

    if answer_relevancy is not None and answer_relevancy < 0.5:
        return "off_target_answer", "Cau tra loi lech trong tam so voi cau hoi."

    if answer_correctness is not None and answer_correctness < 0.75:
        return "partial_answer", "Cau tra loi dung mot phan nhung chua day du."

    return "pass", "Mau dat nguong chat luong toi thieu."


def build_error_analysis_dataframe(
    samples_records: list[dict[str, Any]],
    details_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    merged_rows: list[dict[str, Any]] = []
    details_df = details_df if details_df is not None else pd.DataFrame()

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
            "_retrieved_context_text": _contexts_text(retrieved_contexts),
            "_reference_context_text": _contexts_text(reference_contexts),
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
