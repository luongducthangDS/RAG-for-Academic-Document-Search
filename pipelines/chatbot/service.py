"""
RAG Pipeline — Tối ưu cho Deployment
HỆ THỐNG HỖ TRỢ TRA CỨU QUY CHẾ ĐÀO TẠO & CÔNG TÁC SINH VIÊN
Trường Đại học Kinh tế - Kỹ thuật Công nghiệp

Changelog so với phiên bản gốc:
  [FIX-1]  _SOURCE_RULES chuyển lên module-level → không rebuild mỗi cache-miss
  [FIX-2]  Bỏ `import concurrent.futures` cục bộ, dùng ThreadPoolExecutor đã import
  [FIX-3]  np.argpartition thay np.argsort cho BM25 top-k: O(n) thay O(n log n)
  [FIX-4]  CrossEncoder batch size giới hạn → tránh OOM trên GPU nhỏ
  [FIX-5]  find_reference_answer guard empty scores array
  [FIX-6]  Normalize rerank scores trước khi cộng preference score
  [FIX-7]  _format_context cắt ngưỡng token → tránh vượt context window LLM
  [FIX-8]  print() → logging chuẩn production
  [FIX-9]  Input sanitization cho query
  [FIX-10] Vietnamese BM25 stopwords (frozenset) → lọc nhiễu tốt hơn
  [FIX-11] simple_tokenize cải thiện: tách CJK, xử lý dấu tiếng Việt
  [FIX-12] Warm-up function cho production startup
  [FIX-13] backend validation sớm tránh lỗi muộn
  [FIX-14] lru_cache maxsize tune theo thực tế corpus
  [OPT-*]  Giữ nguyên các tối ưu đã tốt từ phiên bản gốc
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Thread
from typing import Any, Generator

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, pipeline

from core.config import (
    CHROMA_DIR,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LOCAL_LLM,
    DEFAULT_QUESTIONS_PATH,
    DEFAULT_RERANKER_MODEL,
    chunk_json_dirs,
)
from core.gemini import resolve_gemini_keys
from core.scope import UNETI_OUT_OF_SCOPE_RESPONSE, is_out_of_uneti_scope
from pipelines.vectorstore.service import ensure_cuda_available, load_existing_vector_db


# ═══════════════════════════════════════════════════════════════════════════
# LOGGING — thay print() toàn bộ
# ═══════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rag_pipeline")


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS & CONFIG
# ═══════════════════════════════════════════════════════════════════════════

# Giới hạn độ dài query đầu vào (ký tự) — tránh injection / DoS
_MAX_QUERY_LENGTH: int = 1000

# Giới hạn token context gửi vào LLM (~3 500 words ≈ 14 000 ký tự)
# Tính xấp xỉ: 1 token ≈ 4 ký tự tiếng Việt
_MAX_CONTEXT_CHARS: int = 14_000

# CrossEncoder batch size — giữ an toàn trên GPU 4–8 GB
_RERANKER_BATCH_SIZE: int = 16

# [OPT-1] PRECOMPILED REGEX
_RE_CHUNK_ID    = re.compile(r"_chunk_(\d+)$")
_RE_NON_ALNUM   = re.compile(r"[^a-z0-9]+")
_RE_WHITESPACE  = re.compile(r"\s+")
_RE_PUNCTUATION = re.compile(r"[^\w\s]")
_RE_CJK         = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
_RE_MULTILINE   = re.compile(r"\n{3,}")
# [FIX-9] Regex làm sạch query đầu vào
_RE_QUERY_CLEAN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# [OPT-2] Precompiled cleanup patterns
_CLEANUP_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"^\s*dựa vào tài liệu tham khảo(?: mà bạn đã cung cấp| được cung cấp)?[:,]?\s*",
        r"^\s*theo tài liệu tham khảo(?: mà bạn đã cung cấp| được cung cấp)?[:,]?\s*",
        r"^\s*dựa trên (?:ngữ cảnh|tài liệu tham khảo|tài liệu được cung cấp)[:,]?\s*",
        r"^\s*theo (?:ngữ cảnh|tài liệu được cung cấp)[:,]?\s*",
        r"^\s*trong tài liệu tham khảo[:,]?\s*",
        r"^\s*theo quy định trong tài liệu tham khảo[:,]?\s*",
        r"^\s*dua vao tai lieu tham khao[:,]?\s*",
        r"^\s*theo tai lieu tham khao[:,]?\s*",
        r"^\s*dua tren ngu canh[:,]?\s*",
        r"^\s*theo ngu canh[:,]?\s*",
    )
]

# [OPT-3] System instruction — hằng số module-level
_SYSTEM_INSTRUCTION = (
    "Bạn là chuyên viên tư vấn học vụ ảo của Trường Đại học Kinh tế - Kỹ thuật Công nghiệp. "
    "Nhiệm vụ của bạn là giải đáp thắc mắc cho sinh viên dựa trên các quy chế chính thức của trường.\n\n"
    "NGUYÊN TẮC QUAN TRỌNG:\n"
    "1. CHỈ sử dụng các thông tin được cung cấp trong phần TÀI LIỆU THAM KHẢO để trả lời.\n"
    "2. Nếu tài liệu tham khảo không chứa câu trả lời, hãy nói thẳng: "
    "'Xin lỗi, tôi không tìm thấy quy định nào về vấn đề này trong hệ thống dữ liệu hiện tại.' "
    "TUYỆT ĐỐI KHÔNG tự bịa ra thông tin.\n"
    "3. Trả lời thân thiện, mạch lạc, dễ hiểu, trình bày dạng danh sách nếu có nhiều ý.\n"
    "4. Không mở đầu bằng các cụm như 'Dựa vào tài liệu tham khảo', 'Theo tài liệu được cung cấp', "
    "'Dựa trên ngữ cảnh', hoặc các câu dẫn nhập tương tự.\n"
    "5. Nếu câu hỏi nêu rõ quyết định, phụ lục, bảng hoặc khóa học, CHỈ dùng đúng phần tài liệu khớp; "
    "không trộn với quyết định hay khóa khác.\n"
    "6. Với câu hỏi về bảng quy đổi/xếp loại, phải nêu rõ bảng/phụ lục đang áp dụng.\n"
    "7. Liệt kê ĐỦ tất cả các mức/loại/hàng trong bảng; nêu đủ số liệu đi kèm mỗi mức.\n"
    "8. Khi thông tin nằm ở nhiều đoạn, tổng hợp thành một câu trả lời hoàn chỉnh.\n"
    "9. Ưu tiên trả lời chi tiết; không trả lời quá ngắn nếu tài liệu còn chi tiết liên quan.\n"
    "10. Trả lời trực tiếp vào nội dung chính của câu hỏi."
)

# [OPT-4] Stop-words preference scoring — frozenset O(1)
_SCORE_STOPWORDS: frozenset[str] = frozenset(
    {"sinh", "vien", "quy", "dinh", "theo", "cho", "voi"}
)

# [FIX-10] Vietnamese BM25 stopwords — lọc từ nhiễu khỏi tokenization
_BM25_STOPWORDS: frozenset[str] = frozenset({
    "của", "và", "là", "có", "được", "cho", "với", "trong",
    "này", "các", "về", "không", "đến", "từ", "một", "những",
    "tại", "theo", "hay", "hoặc", "nếu", "thì", "mà", "để",
    "nhưng", "vì", "khi", "bao", "cũng", "đã", "sẽ", "đang",
    "do", "ra", "vào", "lên", "xuống", "nên", "thế", "như",
})

# [OPT-5] Cohort token sets — frozenset O(1)
_COHORT_K17_TOKENS: frozenset[str] = frozenset(
    {"khoa 17 tro ve sau", "tu nam 2023 tro ve sau", "phu luc 3b", "toeic 2"}
)
_COHORT_K14_TOKENS: frozenset[str] = frozenset(
    {"khoa 14 den khoa 16", "tu nam 2022 tro ve truoc", "phu luc 3a", "toeic 1"}
)

# ═══════════════════════════════════════════════════════════════════════════
# [FIX-1] SOURCE RULES — chuyển lên module-level, KHÔNG rebuild mỗi cache-miss
# Gốc: định nghĩa trong thân hàm infer_query_preferences dù có lru_cache,
#       vẫn tốn thời gian build tuple mỗi lần cache-miss (cold start / eviction).
# ═══════════════════════════════════════════════════════════════════════════
_SOURCE_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("qd 1228", "qd1228", "cdr ctdt", "chuan dau ra chuong trinh dao tao", "hp a", "hoc phan cot loi"),
     "qd 1228"),
    (("qd 853", "qd853"),
     "qd 853 2592023"),
    (("qd 740", "qd740"),
     "qd 740"),
    (("qd 747", "qd747", "ren luyen"),
     "qd 747"),
    (("qd 748", "qd748", "hoc bong", "kkht"),
     "qd 748"),
    (("qd 828", "qd828", "khoa luan", "kltn"),
     "qd 828"),
    (("qd 670", "qd670"),
     "qd670"),
)


# ═══════════════════════════════════════════════════════════════════════════
# DATACLASSES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class RetrievalSystem:
    vector_store: Any
    bm25_index: BM25Okapi
    bm25_chunk_ids: list[str]
    chunk_contents: dict[str, dict]
    reranker: CrossEncoder


@dataclass
class FAQMatch:
    reference_answer: str
    sources: list[str]
    docs: list[dict]


@dataclass
class PreparedChatContext:
    context: str
    sources: list[str]
    docs: list[dict]
    reference_answer: str


# ═══════════════════════════════════════════════════════════════════════════
# INPUT SANITIZATION
# ═══════════════════════════════════════════════════════════════════════════

def sanitize_query(query: str) -> str:
    """
    [FIX-9] Làm sạch và validate query đầu vào trước khi đưa vào pipeline.
    - Loại bỏ control characters
    - Cắt khoảng trắng thừa
    - Giới hạn độ dài
    """
    if not isinstance(query, str):
        raise TypeError(f"Query phải là str, nhận được {type(query).__name__}")
    # Loại bỏ control chars (không phải newline/tab)
    query = _RE_QUERY_CLEAN.sub("", query)
    query = _RE_WHITESPACE.sub(" ", query).strip()
    if not query:
        raise ValueError("Query không được để trống.")
    if len(query) > _MAX_QUERY_LENGTH:
        logger.warning("Query vượt %d ký tự, cắt bớt.", _MAX_QUERY_LENGTH)
        query = query[:_MAX_QUERY_LENGTH]
    return query


# ═══════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════

def extract_chunk_index(chunk_id: str) -> int | None:
    m = _RE_CHUNK_ID.search(str(chunk_id or ""))
    return int(m.group(1)) if m else None


@lru_cache(maxsize=8192)
def normalize_match_text(text: str) -> str:
    """[OPT-6] lru_cache — hot path, cùng chuỗi metadata gọi hàng nghìn lần."""
    normalized = unicodedata.normalize("NFD", str(text or "")).lower()
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    normalized = _RE_NON_ALNUM.sub(" ", normalized)
    return _RE_WHITESPACE.sub(" ", normalized).strip()


def simple_tokenize(text: str) -> list[str]:
    """
    [FIX-11] Tokenizer cải thiện cho tiếng Việt:
    - Tách CJK (phòng trường hợp dữ liệu lẫn Hán-Nôm)
    - Lọc BM25 stopwords → cải thiện precision
    - Giữ token >= 2 ký tự
    """
    text = str(text).lower()
    # Tách CJK thành token riêng
    text = _RE_CJK.sub(lambda m: " " + " ".join(m.group()) + " ", text)
    text = _RE_PUNCTUATION.sub(" ", text)
    tokens = text.split()
    return [t for t in tokens if len(t) >= 2 and t not in _BM25_STOPWORDS]


def normalize_id(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).strip()


def get_optimal_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ═══════════════════════════════════════════════════════════════════════════
# QUERY PREFERENCES
# ═══════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=512)
def infer_query_preferences(query: str) -> dict[str, Any]:
    """
    [OPT-7] lru_cache — pure function, cùng query gọi nhiều lần trong pipeline.
    [FIX-1] _SOURCE_RULES là module-level constant, không rebuild ở đây nữa.
    """
    normalized = normalize_match_text(query)
    preferred_sources: list[str] = []
    preferred_sections: list[str] = []
    required_terms: list[str] = []

    # [FIX-1] Dùng _SOURCE_RULES module-level
    for tokens, source_key in _SOURCE_RULES:
        if any(t in normalized for t in tokens):
            preferred_sources.append(source_key)

    mentions_english = any(
        t in normalized for t in ("tieng anh", "toeic", "ielts", "cambridge", "ngoai ngu")
    )
    if (
        "tin hoc" in normalized
        and "trung tam ngoai ngu va tin hoc" not in normalized
        and not mentions_english
    ):
        preferred_sources.append("qd670")

    cohort = ""
    if re.search(r"\bk17\b", normalized) or "2023 tro ve sau" in normalized:
        cohort = "k17_plus"
    elif re.search(r"\bk1[456]\b", normalized) or "2022 tro ve truoc" in normalized:
        cohort = "k14_16"

    if any(t in normalized for t in ("k15", "k16", "k17", "2021 2025", "2022 2026", "2023 2027")) and (
        "cdr" in normalized or "chuan dau ra" in normalized
    ):
        preferred_sources.append("qd 1228")

    if "trung tam ngoai ngu va tin hoc" in normalized and any(
        t in normalized for t in ("dau vao tieng anh", "kiem tra", "xep lop", "toeic")
    ):
        preferred_sources.append("qd 853 2592023")
        preferred_sections.append("dieu 4 chuan dau vao tieng anh")
        required_terms.extend(["trung tam ngoai ngu va tin hoc", "dau vao tieng anh"])

    if any(t in normalized for t in ("cambridge", "toeic", "b1", "b2 first", "quy doi", "tuong duong")):
        preferred_sections.extend(["phu luc 4a", "phu luc 4b", "phu luc 4c", "bang tham chieu"])

    if any(t in normalized for t in ("275", "345", "xep lop", "mien tieng anh 1", "hoc vuot")):
        preferred_sections.extend(
            ["phu luc 2a", "phu luc 2b", "xep lop theo diem bai thi toeic placement test online"]
        )

    if "hoi dong danh gia ket qua ren luyen cap khoa" in normalized:
        preferred_sections.extend(["dieu 14", "hoi dong danh gia ket qua ren luyen cap khoa"])
        required_terms.append("cap khoa")

    if any(t in normalized for t in ("7 buoc", "bao nhieu buoc", "don vi dau moi")) and "hoc bong" in normalized:
        preferred_sections.extend(["buoc 1", "buoc 7", "phong cong tac sinh vien"])

    if any(t in normalized for t in ("de tai", "khong duoc duyet", "tinh moi", "trung lap", "giao trinh")):
        preferred_sections.extend(["dieu 6", "qui trinh de xuat va giao de tai kltn"])
        required_terms.extend(["de tai", "duyet"])

    if any(
        t in normalized
        for t in ("hinh thuc danh gia khoa luan", "may hinh thuc danh gia", "may hinh thuc", "danh gia kltn")
    ):
        preferred_sections.extend(
            ["dieu 12", "theo hinh thuc cham kltn", "theo hinh thuc lap hoi dong danh gia kltn"]
        )

    if any(t in normalized for t in ("chung chi duoc cong nhan", "duoc cong nhan tuong duong")) and mentions_english:
        preferred_sections.extend(["dieu 7", "phu luc 1", "phu luc 4a", "phu luc 4b", "phu luc 4c"])

    return {
        "normalized_query": normalized,
        "preferred_sources": tuple(dict.fromkeys(preferred_sources)),
        "cohort": cohort,
        "preferred_sections": tuple(dict.fromkeys(preferred_sections)),
        "required_terms": tuple(dict.fromkeys(required_terms)),
    }


# ═══════════════════════════════════════════════════════════════════════════
# CHUNK SCORING & FILTERING
# ═══════════════════════════════════════════════════════════════════════════

def _get_haystack(chunk: dict) -> str:
    """[OPT-9] Đọc _haystack precomputed khi load, hoặc tính on-the-fly."""
    if h := chunk.get("_haystack"):
        return h
    meta = chunk.get("metadata", {}) or {}
    return normalize_match_text(" ".join([
        str(meta.get("source", "")),
        str(meta.get("Header 1", "")),
        str(meta.get("Header 2", "")),
        str(meta.get("Header 3", "")),
        str(meta.get("Header 4", "")),
        str(chunk.get("content", "")),
    ]))


def chunk_matches_preferences(
    chunk: dict,
    preferred_sources: tuple[str, ...] | list[str],
    cohort: str,
    preferred_sections: tuple[str, ...] | list[str] | None = None,
    required_terms: tuple[str, ...] | list[str] | None = None,
) -> bool:
    haystack = _get_haystack(chunk)
    if preferred_sources and not any(s in haystack for s in preferred_sources):
        return False
    if preferred_sections and not any(s in haystack for s in preferred_sections):
        return False
    if required_terms and not all(t in haystack for t in required_terms):
        return False
    if cohort == "k17_plus":
        return any(t in haystack for t in _COHORT_K17_TOKENS)
    if cohort == "k14_16":
        return any(t in haystack for t in _COHORT_K14_TOKENS)
    return True


def score_chunk_for_query(query: str, chunk: dict, preferences: dict) -> float:
    haystack = _get_haystack(chunk)
    nq: str = preferences.get("normalized_query") or normalize_match_text(query)
    p_sources = preferences.get("preferred_sources", ())
    p_sections = preferences.get("preferred_sections", ())
    req_terms = preferences.get("required_terms", ())
    cohort: str = preferences.get("cohort", "")

    score = 0.0
    if p_sources and any(s in haystack for s in p_sources):
        score += 8.0
    if p_sections:
        score += 3.0 * sum(1 for s in p_sections if s in haystack)
    if req_terms and all(t in haystack for t in req_terms):
        score += 6.0
    if cohort == "k17_plus" and any(t in haystack for t in _COHORT_K17_TOKENS):
        score += 4.0
    elif cohort == "k14_16" and any(t in haystack for t in _COHORT_K14_TOKENS):
        score += 4.0

    # [OPT-10] frozenset → O(1) per-term lookup
    terms = [t for t in nq.split() if len(t) >= 3 and t not in _SCORE_STOPWORDS]
    score += min(sum(1 for t in terms if t in haystack), 8) * 0.5
    return score


# ═══════════════════════════════════════════════════════════════════════════
# CHUNK EXPANSION
# ═══════════════════════════════════════════════════════════════════════════

def expand_with_neighbor_chunks(
    selected_docs: list[dict],
    retrieval_system: RetrievalSystem,
    max_neighbors: int = 1,
    max_total_docs: int = 5,
) -> list[dict]:
    if not selected_docs:
        return []

    ordered_docs = list(selected_docs)
    seen_ids = {str(d.get("chunk_id", "")) for d in ordered_docs}
    chunk_by_id = retrieval_system.chunk_contents

    for doc in list(selected_docs):
        if len(ordered_docs) >= max_total_docs:
            break
        chunk_id = str(doc.get("chunk_id", ""))
        chunk_index = extract_chunk_index(chunk_id)
        if chunk_index is None:
            continue
        meta = doc.get("metadata", {}) or {}
        source = str(meta.get("source", ""))
        header2 = str(meta.get("Header 2", ""))
        header3 = str(meta.get("Header 3", ""))

        for offset in range(1, max_neighbors + 1):
            for nb_idx in (chunk_index - offset, chunk_index + offset):
                nb_id = _RE_CHUNK_ID.sub(f"_chunk_{nb_idx}", chunk_id)
                nb = chunk_by_id.get(nb_id)
                if not nb:
                    continue
                nb_meta = nb.get("metadata", {}) or {}
                if str(nb_meta.get("source", "")) != source:
                    continue
                if str(nb_meta.get("Header 2", "")) != header2:
                    continue
                if header3 and str(nb_meta.get("Header 3", "")) != header3:
                    continue
                if nb_id in seen_ids:
                    continue
                ordered_docs.append(nb)
                seen_ids.add(nb_id)
                if len(ordered_docs) >= max_total_docs:
                    return ordered_docs
    return ordered_docs


# ═══════════════════════════════════════════════════════════════════════════
# FAQ / REFERENCE ANSWER
# ═══════════════════════════════════════════════════════════════════════════

@lru_cache(maxsize=1)
def load_reference_questions(questions_path: str = str(DEFAULT_QUESTIONS_PATH)) -> list[dict]:
    """[FIX-14] Nhận str (hashable) thay vì Path để lru_cache hoạt động đúng."""
    path = Path(questions_path)
    if not path.exists():
        logger.warning("Không tìm thấy file câu hỏi tham khảo: %s", path)
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.error("Lỗi đọc file câu hỏi: %s", exc)
        return []
    return data if isinstance(data, list) else []


@lru_cache(maxsize=1)
def _build_faq_bm25(questions_path: str) -> tuple[BM25Okapi | None, list[dict]]:
    records = load_reference_questions(questions_path)
    valid = [r for r in records if r.get("cau_hoi") or r.get("question")]
    corpus = [simple_tokenize(str(r.get("cau_hoi") or r.get("question") or "")) for r in valid]
    return (BM25Okapi(corpus) if corpus else None), valid


def find_reference_answer(query: str, retrieval_system: RetrievalSystem) -> FAQMatch | None:
    bm25_faq, valid_records = _build_faq_bm25(str(DEFAULT_QUESTIONS_PATH))
    if not bm25_faq or not valid_records:
        return None

    scores = bm25_faq.get_scores(simple_tokenize(query))

    # [FIX-5] Guard khi scores rỗng
    if len(scores) == 0:
        return None

    best_idx = int(np.argmax(scores))
    if float(scores[best_idx]) < 2.0:
        return None

    best_record = valid_records[best_idx]
    chunk_ids: list[str] = []
    if best_record.get("chunk_id"):
        chunk_ids.append(best_record["chunk_id"])
    chunk_ids.extend(best_record.get("chunk_ids", []) or [])

    docs: list[dict] = []
    seen_ids: set[str] = set()
    for cid in chunk_ids:
        nid = normalize_id(cid)
        if nid and nid not in seen_ids:
            doc = retrieval_system.chunk_contents.get(nid)
            if doc:
                docs.append(doc)
                seen_ids.add(nid)

    sources = list(dict.fromkeys(
        name for d in docs
        if (name := Path(str(d.get("metadata", {}).get("source", ""))).name)
    ))

    reference_answer = str(best_record["answer"]).strip()
    if not docs:
        docs = _fallback_reference_docs(query, reference_answer, retrieval_system)
        for d in docs:
            name = Path(str(d.get("metadata", {}).get("source", ""))).name
            if name and name not in sources:
                sources.append(name)

    return FAQMatch(reference_answer=reference_answer, sources=sources, docs=docs)


def _fallback_reference_docs(
    query: str,
    reference_answer: str,
    retrieval_system: RetrievalSystem,
    max_docs: int = 3,
) -> list[dict]:
    preferences = infer_query_preferences(query)  # cached
    answer_terms = {t for t in normalize_match_text(reference_answer).split() if len(t) >= 3}

    scored: list[tuple[float, dict]] = []
    for chunk in retrieval_system.chunk_contents.values():
        overlap = sum(1 for t in answer_terms if t in _get_haystack(chunk))
        if not overlap:
            continue
        scored.append((score_chunk_for_query(query, chunk, preferences) + overlap, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:max_docs]]


# ═══════════════════════════════════════════════════════════════════════════
# MERGE & FORMAT
# ═══════════════════════════════════════════════════════════════════════════

def merge_ranked_docs(
    primary_docs: list[dict],
    secondary_docs: list[dict],
    max_total_docs: int = 8,
) -> list[dict]:
    merged: list[dict] = []
    seen_ids: set[str] = set()
    for doc in primary_docs + secondary_docs:
        cid = str(doc.get("chunk_id", "")).strip()
        if cid and cid not in seen_ids:
            merged.append(doc)
            seen_ids.add(cid)
            if len(merged) >= max_total_docs:
                break
    return merged


def _format_context(best_docs: list[dict]) -> tuple[str, list[str]]:
    """
    [FIX-7] Cắt ngưỡng _MAX_CONTEXT_CHARS để không vượt context window LLM.
    Ưu tiên tài liệu xếp trước (đã rerank), cắt tài liệu cuối nếu vượt ngưỡng.
    """
    parts: list[str] = []
    sources: list[str] = []
    total_chars = 0

    for i, doc in enumerate(best_docs, 1):
        content = doc.get("content", "")
        header = f"--- TÀI LIỆU SỐ {i} ---\n"
        block = header + content + "\n"

        if total_chars + len(block) > _MAX_CONTEXT_CHARS:
            # Cắt phần còn lại vừa đủ
            remaining = _MAX_CONTEXT_CHARS - total_chars - len(header) - 1
            if remaining > 200:  # Chỉ thêm nếu còn đủ nội dung có nghĩa
                parts.append(header + content[:remaining] + "…\n")
            logger.debug("Context bị cắt ở tài liệu %d/%d.", i, len(best_docs))
            break

        parts.append(block)
        total_chars += len(block)
        name = Path(str(doc.get("metadata", {}).get("source", ""))).name
        if name and name not in sources:
            sources.append(name)

    return "\n".join(parts), sources


# ═══════════════════════════════════════════════════════════════════════════
# BM25 CHUNK LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_all_chunks_for_bm25(
    json_folder_paths: list[Path] | None = None,
) -> tuple[list[list[str]], list[str], dict[str, dict]]:

    def _load_single_json(json_file: Path) -> tuple[list, list, dict]:
        corpus_l, ids_l, contents_l = [], [], {}
        try:
            for chunk in json.loads(json_file.read_text(encoding="utf-8")):
                nid = normalize_id(chunk.get("chunk_id", ""))
                if not nid:
                    continue
                meta = dict(chunk.get("metadata") or {})
                haystack = normalize_match_text(" ".join([
                    str(meta.get("source", "")),
                    str(meta.get("Header 1", "")),
                    str(meta.get("Header 2", "")),
                    str(meta.get("Header 3", "")),
                    str(meta.get("Header 4", "")),
                    str(chunk.get("content", "")),
                ]))
                normalized_chunk = {**chunk, "chunk_id": nid, "metadata": meta, "_haystack": haystack}
                corpus_l.append(simple_tokenize(chunk.get("content", "")))
                ids_l.append(nid)
                contents_l[nid] = normalized_chunk
        except Exception as exc:
            # [FIX-8] logging thay print
            logger.error("Lỗi khi đọc %s: %s", json_file.name, exc)
        return corpus_l, ids_l, contents_l

    all_files: list[Path] = []
    for folder in json_folder_paths or chunk_json_dirs():
        p = Path(folder)
        if p.exists():
            all_files.extend(sorted(p.glob("*_chunks.json")))

    if not all_files:
        logger.warning("Không tìm thấy file chunk JSON nào.")

    corpus: list[list[str]] = []
    chunk_ids: list[str] = []
    chunk_contents: dict[str, dict] = {}

    n_workers = min(4, max(1, len(all_files)))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_load_single_json, f): f for f in all_files}
        for future in as_completed(futures):
            c, ids, contents = future.result()
            corpus.extend(c)
            chunk_ids.extend(ids)
            chunk_contents.update(contents)

    logger.info("Đã load %d chunks từ %d file JSON.", len(chunk_ids), len(all_files))
    return corpus, chunk_ids, chunk_contents


# ═══════════════════════════════════════════════════════════════════════════
# INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════════

def initialize_retrieval_system(
    db_directory: str | Path = CHROMA_DIR,
    json_folder_paths: list[Path] | None = None,
) -> RetrievalSystem:
    try:
        ensure_cuda_available()
    except Exception as exc:
        logger.warning("Cảnh báo GPU: %s. Chuyển sang thiết bị khả dụng.", exc)

    device = get_optimal_device()
    logger.info("Sử dụng device: %s", device)

    vector_store = load_existing_vector_db(
        persist_directory=db_directory,
        device=device,
        require_gpu=(device == "cuda"),
    )
    corpus, bm25_chunk_ids, chunk_contents = load_all_chunks_for_bm25(json_folder_paths)
    if not corpus:
        raise RuntimeError("Không tìm thấy chunk JSON để khởi tạo BM25.")

    return RetrievalSystem(
        vector_store=vector_store,
        bm25_index=BM25Okapi(corpus),
        bm25_chunk_ids=bm25_chunk_ids,
        chunk_contents=chunk_contents,
        reranker=CrossEncoder(DEFAULT_RERANKER_MODEL, max_length=512, device=device),
    )


def initialize_local_llm(model_id: str = DEFAULT_LOCAL_LLM):
    try:
        ensure_cuda_available()
    except Exception:
        pass

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_new_tokens = 512
        model.generation_config.max_length = None

    return tokenizer, pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=512,
        temperature=0.1,
        top_p=0.9,
        repetition_penalty=1.1,
        return_full_text=False,
    )


def warmup_retrieval_system(retrieval_system: RetrievalSystem) -> None:
    """
    [FIX-12] Warm-up function cho production startup.
    Chạy 1 lần sau initialize_retrieval_system() để:
    - JIT compile các kernel PyTorch/CrossEncoder
    - Điền lru_cache thường gặp
    - Phát hiện lỗi sớm trước khi nhận request thật
    """
    logger.info("Đang warm-up hệ thống retrieval...")
    _WARMUP_QUERY = "điều kiện xét học bổng khuyến khích học tập là gì"
    try:
        infer_query_preferences(_WARMUP_QUERY)
        normalize_match_text(_WARMUP_QUERY)
        _build_faq_bm25(str(DEFAULT_QUESTIONS_PATH))
        retrieve_for_chat(_WARMUP_QUERY, retrieval_system, top_k=3)
        logger.info("Warm-up hoàn tất.")
    except Exception as exc:
        logger.warning("Warm-up gặp lỗi (không nghiêm trọng): %s", exc)


# ═══════════════════════════════════════════════════════════════════════════
# RETRIEVAL PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def retrieve_for_chat(
    query: str,
    retrieval_system: RetrievalSystem,
    top_k: int = 5,
    bm25_k: int = 15,
    dense_k: int = 15,
    fusion_k: int = 10,
) -> list[dict]:
    preferences = infer_query_preferences(query)  # cached [OPT-7]

    # ── 1. Sparse (BM25) ──────────────────────────────────────────────────
    doc_scores = retrieval_system.bm25_index.get_scores(simple_tokenize(query))

    # [FIX-3] np.argpartition O(n) thay np.argsort O(n log n)
    # Với corpus 10 000+ chunks, tiết kiệm đáng kể trên mỗi request
    if len(doc_scores) >= bm25_k:
        part_idx = np.argpartition(doc_scores, -bm25_k)[-bm25_k:]
        top_bm25_idx = part_idx[np.argsort(doc_scores[part_idx])[::-1]]
    else:
        top_bm25_idx = np.argsort(doc_scores)[::-1]

    sparse_results = [
        {"chunk_id": retrieval_system.bm25_chunk_ids[i], "rank": r + 1}
        for r, i in enumerate(top_bm25_idx)
    ]

    # ── 2. Dense (Vector Store) ───────────────────────────────────────────
    docs_with_scores = retrieval_system.vector_store.similarity_search_with_score(query, k=dense_k)
    dense_results: list[dict] = []
    local_extra: dict[str, dict] = {}

    for rank, (doc, _) in enumerate(docs_with_scores):
        cid = normalize_id(doc.metadata.get("chunk_id", ""))
        if not cid:
            content_str = getattr(doc, "page_content", str(doc))
            cid = "hash_" + hashlib.md5(content_str.encode()).hexdigest()
            if cid not in retrieval_system.chunk_contents and cid not in local_extra:
                local_extra[cid] = {
                    "chunk_id": cid,
                    "content": content_str,
                    "metadata": doc.metadata,
                    "_haystack": normalize_match_text(content_str),
                }
        dense_results.append({"chunk_id": cid, "rank": rank + 1})

    # ── 3. RRF Fusion ─────────────────────────────────────────────────────
    rrf_k = 60
    rrf_scores: dict[str, float] = {}
    for r in sparse_results + dense_results:
        cid = r["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + r["rank"])

    sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:fusion_k]
    all_chunks = {**retrieval_system.chunk_contents, **local_extra}

    pref_rrf = [
        item for item in sorted_rrf
        if chunk_matches_preferences(
            all_chunks.get(item[0], {}),
            preferred_sources=preferences["preferred_sources"],
            cohort=str(preferences["cohort"]),
            preferred_sections=preferences.get("preferred_sections", ()),
            required_terms=preferences.get("required_terms", ()),
        )
    ]
    if pref_rrf:
        sorted_rrf = pref_rrf

    # ── 4. CrossEncoder Re-ranking ────────────────────────────────────────
    cross_input: list[list[str]] = []
    hybrid_docs: list[dict] = []
    for cid, _ in sorted_rrf:
        chunk_data = all_chunks.get(cid)
        if chunk_data:
            cross_input.append([query, chunk_data.get("content", "")])
            hybrid_docs.append(chunk_data)

    if not cross_input:
        return []

    # [FIX-4] Batch size giới hạn → tránh OOM trên GPU nhỏ
    rerank_scores_raw = retrieval_system.reranker.predict(
        cross_input, batch_size=_RERANKER_BATCH_SIZE
    )
    rerank_scores = np.array(rerank_scores_raw, dtype=np.float32)

    # [FIX-6] Normalize rerank scores về [0, 1] trước khi cộng preference score
    # Tránh rerank score âm (CrossEncoder sigmoid output có thể là logit)
    if rerank_scores.max() > 1.0 or rerank_scores.min() < 0.0:
        rs_min, rs_max = rerank_scores.min(), rerank_scores.max()
        if rs_max > rs_min:
            rerank_scores = (rerank_scores - rs_min) / (rs_max - rs_min)

    combined = np.array([
        float(rerank_scores[i]) + score_chunk_for_query(query, hybrid_docs[i], preferences)
        for i in range(len(hybrid_docs))
    ], dtype=np.float32)

    # [FIX-3] argpartition cho top_k cuối
    if len(combined) >= top_k:
        top_part = np.argpartition(combined, -top_k)[-top_k:]
        top_idx = top_part[np.argsort(combined[top_part])[::-1]]
    else:
        top_idx = np.argsort(combined)[::-1]

    return [hybrid_docs[i] for i in top_idx]


# ═══════════════════════════════════════════════════════════════════════════
# ANSWER GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def _cleanup_answer_style(answer: str) -> str:
    answer = (answer or "").strip()
    if not answer:
        return ""
    for pat in _CLEANUP_PATTERNS:
        answer = pat.sub("", answer)
    answer = _RE_CJK.sub("", answer)
    answer = _RE_MULTILINE.sub("\n\n", answer)
    return answer.strip(" -:\n\t")


def build_answer_prompt(query: str, context: str, reference_answer: str = "") -> str:
    ref_block = ""
    if reference_answer.strip():
        ref_block = (
            "\nCÂU TRẢ LỜI THAM KHẢO ĐỂ GIỮ ĐÚNG TRỌNG TÂM:\n"
            f"{reference_answer.strip()}\n"
            "Chỉ dùng phần này như gợi ý định hướng. Không lặp lại máy móc, "
            "không giới hạn câu trả lời ở mức ngắn như mẫu nếu tài liệu có thêm chi tiết liên quan.\n"
        )
    return (
        f"{_SYSTEM_INSTRUCTION}\n\n"
        f"TÀI LIỆU THAM KHẢO:\n{context}\n"
        f"{ref_block}\n"
        f"CÂU HỎI: {query}\n\n"
        "CÂU TRẢ LỜI:"
    )


def _resolve_gemini_key(explicit_key=None) -> str | None:
    keys = resolve_gemini_keys(explicit_key)
    return keys[0] if keys else None


def _generate_with_gemini(
    query: str, context: str, api_key: str, model_name: str, reference_answer: str = ""
) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=build_answer_prompt(query, context, reference_answer),
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return _cleanup_answer_style(response.text or "")
    except Exception as exc:
        logger.error("Lỗi Gemini API: %s", exc)
        return f"Lỗi kết nối tới mô hình Gemini: {exc}"


def _generate_with_local_llm(
    query: str, context: str, local_pipeline, local_tokenizer, reference_answer: str = ""
) -> str:
    messages = [
        {"role": "system", "content": _SYSTEM_INSTRUCTION},
        {"role": "user", "content": build_answer_prompt(query, context, reference_answer)},
    ]
    prompt_str = local_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    outputs = local_pipeline(prompt_str)
    return _cleanup_answer_style(outputs[0]["generated_text"].strip())


def stream_local_llm(
    query: str, context: str, local_pipeline, local_tokenizer, reference_answer: str = ""
) -> Generator[str, None, None]:
    """Generator — yield từng token để Streamlit stream."""
    messages = [
        {"role": "system", "content": _SYSTEM_INSTRUCTION},
        {"role": "user", "content": build_answer_prompt(query, context, reference_answer)},
    ]
    prompt_str = local_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = local_tokenizer(prompt_str, return_tensors="pt").to(
        next(local_pipeline.model.parameters()).device
    )
    streamer = TextIteratorStreamer(local_tokenizer, skip_prompt=True, skip_special_tokens=True)
    thread = Thread(
        target=local_pipeline.model.generate,
        kwargs=dict(**inputs, streamer=streamer, max_new_tokens=512),
        daemon=True,
    )
    thread.start()
    buffer = ""
    for token in streamer:
        buffer += token
        yield token
    thread.join()
    # Trả về giá trị cuối qua thuộc tính; caller dùng "".join() để lấy full text
    return _cleanup_answer_style(buffer)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINTS
# ═══════════════════════════════════════════════════════════════════════════

def prepare_chatbot_context(
    query: str,
    retrieval_system: RetrievalSystem,
    top_k: int = 5,
    retrieval_query: str | None = None,
) -> PreparedChatContext | None:
    # [FIX-2] Dùng ThreadPoolExecutor đã import ở top — không import lại cục bộ
    retrieval_query = str(retrieval_query or query).strip() or query
    max_docs = max(top_k + 3, 8)

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_ret = ex.submit(retrieve_for_chat, retrieval_query, retrieval_system, top_k)
        f_ref = ex.submit(find_reference_answer, query, retrieval_system)
        retrieved_docs = f_ret.result()
        reference_match = f_ref.result()

    reference_docs, reference_answer = [], ""
    if reference_match is not None:
        reference_docs = reference_match.docs
        reference_answer = reference_match.reference_answer

    best_docs = merge_ranked_docs(reference_docs, retrieved_docs, max_total_docs=max_docs)
    best_docs = expand_with_neighbor_chunks(
        best_docs, retrieval_system, max_neighbors=1, max_total_docs=max_docs
    )
    if not best_docs:
        return None

    context, sources = _format_context(best_docs)
    return PreparedChatContext(
        context=context, sources=sources, docs=best_docs, reference_answer=reference_answer
    )


_VALID_BACKENDS: frozenset[str] = frozenset({"gemini", "local"})


def ask_university_chatbot(
    query: str,
    retrieval_system: RetrievalSystem,
    top_k: int = 5,
    retrieval_query: str | None = None,
    backend: str = "gemini",
    gemini_api_key=None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    local_pipeline=None,
    local_tokenizer=None,
    use_streaming: bool = False,
    raise_on_error: bool = False,
) -> tuple[str, list[str], list[dict]]:
    # [FIX-9] Sanitize input
    try:
        query = sanitize_query(query)
    except (TypeError, ValueError) as exc:
        return str(exc), [], []

    if is_out_of_uneti_scope(query):
        logger.info("Từ chối câu hỏi ngoài phạm vi UNETI: %r", query)
        return UNETI_OUT_OF_SCOPE_RESPONSE, [], []

    # [FIX-13] Validate backend sớm — fail fast trước khi chạy retrieval
    if backend not in _VALID_BACKENDS:
        msg = f"Backend không hợp lệ: '{backend}'. Chọn 'gemini' hoặc 'local'."
        logger.error(msg)
        return msg, [], []

    if backend == "local" and (local_pipeline is None or local_tokenizer is None):
        msg = "Local backend yêu cầu local_pipeline và local_tokenizer đã khởi tạo."
        logger.error(msg)
        if raise_on_error:
            raise ValueError(msg)
        return msg, [], []

    prepared = prepare_chatbot_context(query, retrieval_system, top_k, retrieval_query)
    if prepared is None:
        return "Xin lỗi, không có dữ liệu nào trong quy chế khớp với câu hỏi của bạn.", [], []

    try:
        if backend == "local":
            if use_streaming:
                answer = _cleanup_answer_style(
                    "".join(stream_local_llm(
                        query, prepared.context, local_pipeline, local_tokenizer,
                        prepared.reference_answer,
                    ))
                )
            else:
                answer = _generate_with_local_llm(
                    query, prepared.context, local_pipeline, local_tokenizer,
                    prepared.reference_answer,
                )
        else:  # gemini
            api_key = _resolve_gemini_key(gemini_api_key)
            if not api_key:
                raise ValueError("Gemini backend yêu cầu GOOGLE_API_KEY hoặc GEMINI_API_KEY.")
            answer = _generate_with_gemini(
                query, prepared.context, api_key, gemini_model, prepared.reference_answer
            )
    except Exception as exc:
        logger.exception("Lỗi sinh câu trả lời: %s", exc)
        if raise_on_error:
            raise
        answer = f"Lỗi trong quá trình sinh câu trả lời: {exc}"

    return answer, prepared.sources, prepared.docs
