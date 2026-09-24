from __future__ import annotations

import re
import unicodedata


UNETI_OUT_OF_SCOPE_RESPONSE = (
    "Xin lỗi, tôi chỉ hỗ trợ tra cứu Quy chế Đào tạo và Công tác Sinh viên "
    "tại Trường Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI).\n\n"
    "Bạn có câu hỏi nào về học vụ, quy chế đào tạo, học phần, tốt nghiệp, "
    "học bổng hoặc các thủ tục của trường không?"
)

_UNETI_ALIASES: tuple[str, ...] = (
    "uneti",
    "dai hoc kinh te ky thuat cong nghiep",
    "truong dai hoc kinh te ky thuat cong nghiep",
    "dh kinh te ky thuat cong nghiep",
    "dhktktcn",
    "dai hoc kt kt cong nghiep",
    "truong minh",
    "truong ta",
)

_EXPLICIT_OTHER_SCHOOL_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\btruong\s+(?:dai hoc|cao dang|cd|dh)?\s*khac\b",
        r"\bcac\s+truong\s+(?:dai hoc|cao dang|cd|dh)?\s*khac\b",
        r"\bnhung\s+truong\s+(?:dai hoc|cao dang|cd|dh)?\s*khac\b",
        r"\btruong\s+ngoai\s+uneti\b",
        r"\bngoai\s+truong\s+(?:minh|ta|uneti)\b",
        r"\bso\s+sanh\b.*\b(?:truong|dai hoc|dh|cao dang|cd)\b",
    )
)

_KNOWN_OTHER_SCHOOLS: tuple[str, ...] = (
    "bach khoa",
    "hust",
    "kinh te quoc dan",
    "ngoai thuong",
    "ftu",
    "thuong mai",
    "tmu",
    "fpt",
    "rmit",
    "vinuni",
    "phenikaa",
    "ptit",
    "buu chinh vien thong",
    "giao thong van tai",
    "thuy loi",
    "mo dia chat",
    "cong nghiep ha noi",
    "haui",
    "cong nghiep thanh pho ho chi minh",
    "iuh",
    "su pham ky thuat",
    "ute",
    "ueh",
    "uit",
    "hcmus",
    "hanu",
    "dai hoc quoc gia",
    "quoc gia ha noi",
    "quoc gia tp hcm",
    "van lang",
    "ngan hang",
    "tai chinh",
    "ngoai giao",
)

_KNOWN_OTHER_SCHOOL_ACRONYMS: tuple[str, ...] = (
    "hust",
    "ftu",
    "tmu",
    "fpt",
    "rmit",
    "ptit",
    "haui",
    "iuh",
    "ute",
    "ueh",
    "uit",
    "hcmus",
    "hanu",
)

_OTHER_INSTITUTION_RE = re.compile(
    r"\b(?:truong\s+(?:dai hoc|dh|cao dang|cd)|hoc vien|dh|cd)\s+"
    r"(?!(?:kinh te ky thuat cong nghiep|kt kt cong nghiep|uneti)\b)"
    r"([a-z0-9]+(?:\s+[a-z0-9]+){0,7})"
)

def normalize_scope_text(text: str) -> str:
    normalized = unicodedata.normalize("NFD", str(text or "").lower()).replace("đ", "d")
    normalized = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _mentions_known_other_school(normalized: str) -> bool:
    if any(re.search(rf"\b{re.escape(acronym)}\b", normalized) for acronym in _KNOWN_OTHER_SCHOOL_ACRONYMS):
        return True
    if re.search(r"\b(?:voi|cua|va|truong|dai hoc|dh)\s+neu\b", normalized):
        return True
    return any(school in normalized for school in _KNOWN_OTHER_SCHOOLS)


def is_out_of_uneti_scope(query: str) -> bool:
    """
    Trả True khi câu hỏi nêu rõ trường/tổ chức khác UNETI.

    Đây là guard rule-based chạy trước retrieval để tránh trường hợp tài liệu UNETI
    khớp từ khóa bề mặt rồi mô hình vẫn trả lời cho một trường khác.
    """
    normalized = normalize_scope_text(query)
    if not normalized:
        return False

    mentions_uneti = any(alias in normalized for alias in _UNETI_ALIASES)

    if any(pattern.search(normalized) for pattern in _EXPLICIT_OTHER_SCHOOL_PATTERNS):
        return True

    if _mentions_known_other_school(normalized):
        return True

    match = _OTHER_INSTITUTION_RE.search(normalized)
    if not match:
        return False

    school_name = match.group(1).strip()
    if any(alias in school_name or school_name in alias for alias in _UNETI_ALIASES):
        return False

    if mentions_uneti and any(token in normalized for token in ("uneti", "truong minh", "truong ta")):
        comparison_markers = ("voi", "so sanh", "khac gi", "giong", "hon", "truong khac")
        return any(marker in normalized for marker in comparison_markers)

    return True
