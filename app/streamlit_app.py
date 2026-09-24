"""
app.py
──────
Giao diện Streamlit cho hệ thống RAG:
  "Hệ thống RAG Hỗ trợ Tra cứu Quy chế Đào tạo và Công tác Sinh viên
   tại Trường Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI)"

Các thay đổi so với phiên bản cũ:
  - Đồng bộ import với prompts.py v2.0 (bỏ SYSTEM_PROMPT_QWEN_ONLY → SYSTEM_PROMPT_FALLBACK,
    thêm LOW_CONFIDENCE_SUFFIX, DEFAULT_TOP_K)
  - Mở rộng phạm vi smalltalk để bao gồm cả câu hỏi về "công tác sinh viên"
  - Tách hàm khởi tạo thành `_init_session_state()` và `_load_sidebar_config()`
    để dễ bảo trì
  - Thêm spinner chi tiết theo từng bước pipeline
  - Logging lỗi ra stderr thay vì chỉ hiển thị trên UI
  - query_rewrite áp dụng với MỌI câu hỏi (không chỉ < 6 token) khi bật toggle,
    phù hợp hơn với đề tài tốt nghiệp
  - Thêm hằng số MODE_* và CHAT_MODES vào một chỗ, dễ mở rộng
  - Bổ sung type hint đầy đủ

Phiên bản: 2.0  |  Cập nhật: 2025
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import streamlit as st

# ── Đường dẫn gốc ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ── Internal imports ────────────────────────────────────────────────────────────
from app.history import list_recent_questions, new_session_id, save_history
from app.prompts import (
    DEFAULT_TOP_K,
    LOW_CONFIDENCE_SUFFIX,
    NO_CONTEXT_RESPONSE,
    OUT_OF_SCOPE_RESPONSE,
    SYSTEM_PROMPT_FALLBACK,
    SYSTEM_PROMPT_QUERY_REWRITE,
    SYSTEM_PROMPT_RAG,
    build_query_rewrite_message,
)
from core.config import CHROMA_DIR, DEFAULT_LOCAL_LLM, chunk_json_dirs
from core.scope import is_out_of_uneti_scope

# ── Logging ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("uneti.app")

# ── Hằng số giao diện ───────────────────────────────────────────────────────────
LOGO_PATH = PROJECT_ROOT / "app" / "logo" / "UNETI_Logo.png"

MODE_RETRIEVAL = "Qwen + Truy xuất tài liệu"
MODE_FALLBACK  = "Chỉ dùng Qwen (không có tài liệu)"
CHAT_MODES     = [MODE_RETRIEVAL, MODE_FALLBACK]

# ── Smalltalk patterns (NFC-normalised, lowercase) ──────────────────────────────
_SMALLTALK_PATTERNS: list[str] = [
    r"^(chao|chào)( ban| bạn)?$",
    r"^(hello|hi|alo|hey)$",
    r"^(cam on|cảm ơn|thanks)( ban| bạn)?$",
    r"^(tam biet|tạm biệt|bye)$",
    r"^(ban la ai|bạn là ai)(\?)?$",
    r"^(giup toi|giúp tôi|ho tro toi|hỗ trợ tôi)$",
    r"^(xin chao|xin chào)( ban| bạn)?$",
    r"^ok+$",
]

# ═══════════════════════════════════════════════════════════════════════════════
# Named tuples
# ═══════════════════════════════════════════════════════════════════════════════

class DeviceInfo(NamedTuple):
    type: str
    name: str


class SourceRow(NamedTuple):
    chunk_id: str
    source: str
    preview: str


# ═══════════════════════════════════════════════════════════════════════════════
# Tiện ích chung
# ═══════════════════════════════════════════════════════════════════════════════

def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").strip().lower()
    return re.sub(r"\s+", " ", text)


def make_message(role: str, content: str, **extra) -> dict:
    msg = {"role": role, "content": content, "created_at": now_iso()}
    msg.update(extra)
    return msg


# ═══════════════════════════════════════════════════════════════════════════════
# Smalltalk
# ═══════════════════════════════════════════════════════════════════════════════

def is_smalltalk(query: str) -> bool:
    normalized = normalize_text(query)
    if not normalized:
        return True
    return any(re.fullmatch(p, normalized) for p in _SMALLTALK_PATTERNS)


def build_smalltalk_response(query: str) -> str:
    normalized = normalize_text(query)
    if any(t in normalized for t in ("cảm ơn", "cam on", "thanks")):
        return (
            "Không có gì! Bạn cứ đặt câu hỏi về quy chế đào tạo, "
            "công tác sinh viên, học phần hoặc chuẩn đầu ra — tôi luôn sẵn sàng hỗ trợ."
        )
    if any(t in normalized for t in ("tạm biệt", "tam biet", "bye")):
        return (
            "Chào bạn! Khi cần tra cứu thông tin học vụ hoặc quy chế UNETI, "
            "bạn cứ quay lại đặt câu hỏi nhé."
        )
    if any(t in normalized for t in ("bạn là ai", "ban la ai")):
        return (
            "Tôi là trợ lý RAG hỗ trợ tra cứu Quy chế Đào tạo và Công tác Sinh viên "
            "tại Trường Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI). "
            "Bạn có thể hỏi về quy chế, học phần, điều kiện tốt nghiệp, "
            "học bổng, kỷ luật sinh viên hoặc chuẩn đầu ra."
        )
    return (
        "Chào bạn! Bạn có thể hỏi về quy chế đào tạo, công tác sinh viên, "
        "học phần, thủ tục học vụ hoặc chuẩn đầu ra tại UNETI."
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Follow-up & contextualization
# ═══════════════════════════════════════════════════════════════════════════════

def _get_previous_user_message(messages: list[dict]) -> str:
    user_msgs = [m.get("content", "").strip() for m in messages if m.get("role") == "user"]
    return user_msgs[-2] if len(user_msgs) >= 2 else ""


def _is_followup_query(query: str) -> bool:
    normalized = normalize_text(query)
    if not normalized:
        return False

    tokens = normalized.split()

    # Từ khoá chủ đề rõ ràng → KHÔNG phải follow-up
    explicit_topic_markers = [
        "qd-", "qđ-", "qd ", "qđ ",
        "toeic", "ielts", "cambridge",
        "hoc bong", "kkht", "ren luyen",
        "mien thi", "quy trinh", "hieu luc",
        "k17", "k16", "k15",
        "kltn", "khoa luan",
        "tin hoc", "ngoai ngu", "hoc phan",
        "ky luat", "khen thuong",           # mở rộng: công tác sinh viên
        "hoc phi", "mien giam",
    ]
    if any(m in normalized for m in explicit_topic_markers):
        return False

    standalone_intent_markers = [
        "phan loai", "quy doi", "quy trinh", "dieu kien",
        "hieu luc", "vai tro", "thanh phan",
        "muc hoc bong", "he so", "diem", "muc",
        "hoc bong", "toeic", "mien thi", "ren luyen",
    ]
    if any(m in normalized for m in standalone_intent_markers):
        return False

    followup_markers = [
        "cái này", "điều này", "mục này", "trường hợp này",
        "như vậy", "còn cái", "còn loại", "còn mức",
        "loại đó", "mức đó", "từng loại", "từng mức",
        "cái trên", "ý trên", "phần trên", "câu trên",
        "vậy còn", "thế còn", "rồi sao",
    ]
    if any(m in normalized for m in followup_markers):
        return True

    pronoun_tokens = {"nó", "đó", "ấy", "kia", "này", "trên", "dưới"}
    if any(t in pronoun_tokens for t in tokens):
        return True

    return len(tokens) <= 3


def contextualize_query(query: str, messages: list[dict]) -> str:
    prev = _get_previous_user_message(messages)
    if not prev or not _is_followup_query(query):
        return query
    return f"Câu hỏi trước: {prev}\nCâu hỏi hiện tại: {query}"


# ═══════════════════════════════════════════════════════════════════════════════
# Metadata & persistence
# ═══════════════════════════════════════════════════════════════════════════════

def _build_request_metadata() -> dict[str, str]:
    metadata: dict[str, str] = {}
    context = getattr(st, "context", None)
    if context is None:
        return metadata

    for attr, key in (("user_agent", "user_agent"), ("ip_address", "client_ip")):
        val = getattr(context, attr, None)
        if val:
            metadata[key] = str(val)

    headers = getattr(context, "headers", None)
    if headers:
        fwd = headers.get("X-Forwarded-For") or headers.get("x-forwarded-for")
        if fwd:
            metadata["forwarded_for"] = str(fwd)

    return metadata


def persist_current_session() -> None:
    metadata = _build_request_metadata()
    metadata["chat_mode"] = st.session_state.get("chat_mode", MODE_RETRIEVAL)
    messages_snapshot = [dict(m) for m in st.session_state.messages]
    threading.Thread(
        target=save_history,
        kwargs={
            "session_id": st.session_state.session_id,
            "messages": messages_snapshot,
            "metadata": metadata,
        },
        daemon=True,
    ).start()


# ═══════════════════════════════════════════════════════════════════════════════
# Cached resources
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def detect_device() -> DeviceInfo:
    import torch

    if torch.cuda.is_available():
        return DeviceInfo("CUDA", torch.cuda.get_device_name(0))
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return DeviceInfo("MPS", "Apple Silicon (MPS)")
    return DeviceInfo("CPU", "CPU")


@st.cache_resource(show_spinner=False)
def setup_ngrok(token: str) -> str | None:
    if not token:
        return None
    try:
        from pyngrok import ngrok

        ngrok.set_auth_token(token)
        return str(ngrok.connect(8501, "http"))
    except Exception as exc:
        logger.warning("Ngrok setup failed: %s", exc)
        return f"ERROR:{exc}"


@st.cache_resource(show_spinner=False)
def get_retrieval_system(db_dir: str):
    from pipelines.chatbot import initialize_retrieval_system

    return initialize_retrieval_system(
        db_directory=db_dir,
        json_folder_paths=chunk_json_dirs(),
    )


@st.cache_resource(show_spinner=False)
def get_local_llm(model_id: str):
    from pipelines.chatbot import initialize_local_llm

    return initialize_local_llm(model_id=model_id)


# ═══════════════════════════════════════════════════════════════════════════════
# Streaming & generation
# ═══════════════════════════════════════════════════════════════════════════════

def stream_pipeline(pipeline, tokenizer, system: str, user: str):
    """Sinh token theo dạng stream từ Qwen pipeline."""
    from threading import Thread

    from transformers import TextIteratorStreamer

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(pipeline.device)
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    thread = Thread(
        target=pipeline.model.generate,
        kwargs=dict(**inputs, streamer=streamer, max_new_tokens=512),
        daemon=True,
    )
    thread.start()
    try:
        for token in streamer:
            yield token
    finally:
        thread.join()


def collect_stream_output(pipeline, tokenizer, system: str, user: str) -> str:
    return "".join(stream_pipeline(pipeline, tokenizer, system=system, user=user)).strip(" -:\n\t")


def rewrite_query(raw_query: str, pipeline, tokenizer) -> str:
    """Viết lại câu hỏi để cải thiện truy xuất vector."""
    result = collect_stream_output(
        pipeline,
        tokenizer,
        system=SYSTEM_PROMPT_QUERY_REWRITE,
        user=build_query_rewrite_message(raw_query),
    ).strip()
    # Nếu model trả về chuỗi rỗng → câu hỏi ngoài phạm vi
    return result if result else ""


@st.cache_data(show_spinner=False, ttl=300)
def rewrite_query_cached(raw_query: str, model_id: str) -> str:
    tokenizer, pipeline = get_local_llm(model_id)
    return rewrite_query(raw_query, pipeline, tokenizer)


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline helpers (lazy import)
# ═══════════════════════════════════════════════════════════════════════════════

def prepare_chatbot_context(*args, **kwargs):
    from pipelines.chatbot import prepare_chatbot_context as _fn

    return _fn(*args, **kwargs)


def build_chatbot_answer_prompt(*args, **kwargs):
    from pipelines.chatbot import build_answer_prompt as _fn

    return _fn(*args, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# Source display
# ═══════════════════════════════════════════════════════════════════════════════

def chunks_to_source_rows(chunks: list[dict]) -> list[SourceRow]:
    return [
        SourceRow(
            chunk_id=chunk.get("chunk_id", ""),
            source=Path(str(chunk.get("metadata", {}).get("source", ""))).name,
            preview=chunk.get("content", "")[:300].replace("\n", " "),
        )
        for chunk in chunks
    ]


def render_sources(rows: list[SourceRow]) -> None:
    if not rows:
        st.caption("Không có tài liệu nào được truy xuất.")
        return
    for row in rows:
        st.markdown(f"- `{row.chunk_id}` | **{row.source}**")
        st.caption(row.preview)


# ═══════════════════════════════════════════════════════════════════════════════
# Session state & sidebar
# ═══════════════════════════════════════════════════════════════════════════════

def _init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = new_session_id()
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _load_sidebar_config() -> dict:
    """Render sidebar và trả về dict cấu hình runtime."""
    admin_password = os.environ.get("CHAT_HISTORY_ADMIN_PASSWORD", "")
    admin_unlocked = False

    with st.sidebar:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width="stretch")

        st.header("⚙️ Cấu hình")

        try:
            device = detect_device()
        except Exception:
            device = DeviceInfo("UNKNOWN", "Không xác định")

        st.success(f"Thiết bị: **{device.name}**")

        chat_mode = st.radio(
            "Chế độ hỏi đáp",
            options=CHAT_MODES,
            index=0,
            help=(
                f"**{MODE_RETRIEVAL}**: Truy xuất tài liệu quy chế rồi sinh câu trả lời.\n\n"
                f"**{MODE_FALLBACK}**: Qwen trả lời dựa trên kiến thức chung, không có tài liệu."
            ),
        )
        st.session_state.chat_mode = chat_mode

        db_dir       = st.text_input("Chroma DB", value=str(CHROMA_DIR))
        local_model  = st.text_input("Qwen model ID", value=DEFAULT_LOCAL_LLM)
        top_k        = st.slider(
            "Số đoạn tài liệu truy xuất",
            min_value=1, max_value=10, value=DEFAULT_TOP_K,
            help="Số lượng đoạn văn bản được truy xuất từ ChromaDB cho mỗi câu hỏi.",
        )
        use_rewrite  = st.toggle(
            "Viết lại câu hỏi trước khi tìm kiếm",
            value=True,
            help="Chuyển câu hỏi khẩu ngữ thành truy vấn chuyên ngành để tìm kiếm chính xác hơn.",
        )
        use_followup = st.toggle(
            "Hiểu câu hỏi nối tiếp",
            value=True,
            help="Kết hợp câu hỏi hiện tại với câu hỏi trước nếu phát hiện là câu hỏi tiếp nối.",
        )

        st.caption(f"Mã phiên: `{st.session_state.session_id}`")

        if st.button("🗑️ Xóa lịch sử chat"):
            st.session_state.session_id = new_session_id()
            st.session_state.messages   = []
            st.rerun()

        # ngrok (tuỳ chọn)
        ngrok_result = setup_ngrok(os.environ.get("NGROK_AUTH_TOKEN", ""))
        if ngrok_result:
            if ngrok_result.startswith("ERROR:"):
                st.warning(f"Ngrok lỗi: {ngrok_result[6:]}")
            else:
                st.success(f"🌐 Public URL: {ngrok_result}")

        # Quản trị (ẩn theo mật khẩu)
        if admin_password:
            entered = st.text_input("🔑 Mã quản trị", type="password")
            admin_unlocked = entered == admin_password
            if entered and not admin_unlocked:
                st.warning("Mã quản trị không đúng.")

        if admin_unlocked:
            recent = list_recent_questions(limit=15)
            with st.expander("📋 Câu hỏi gần đây", expanded=False):
                if not recent:
                    st.caption("Chưa có dữ liệu lịch sử.")
                for row in recent:
                    who = row["user_name"] or row["client_ip"] or row["label"]
                    st.markdown(f"- `{row['asked_at']}` | `{who}`")
                    st.caption(row["question"])

    return {
        "device":       device,
        "chat_mode":    chat_mode,
        "db_dir":       db_dir,
        "local_model":  local_model,
        "top_k":        top_k,
        "use_rewrite":  use_rewrite,
        "use_followup": use_followup,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Xử lý câu hỏi (RAG pipeline)
# ═══════════════════════════════════════════════════════════════════════════════

def _handle_retrieval_mode(
    prompt: str,
    cfg: dict,
    tokenizer,
    pipeline,
) -> tuple[str, list[dict]]:
    """
    Chạy pipeline RAG đầy đủ:
      1. Contextualize → 2. Rewrite → 3. Retrieve → 4. Generate

    Trả về (answer, retrieved_chunks).
    """
    if is_out_of_uneti_scope(prompt):
        return OUT_OF_SCOPE_RESPONSE, []

    # 1. Contextualize (follow-up)
    search_query = prompt
    if cfg["use_followup"]:
        search_query = contextualize_query(prompt, st.session_state.messages)

    # 2. Viết lại câu hỏi
    if cfg["use_rewrite"]:
        with st.spinner("🔍 Đang phân tích và viết lại câu hỏi..."):
            rewritten = rewrite_query_cached(search_query, cfg["local_model"])
        # Nếu rewrite trả về rỗng → câu hỏi ngoài phạm vi UNETI
        if not rewritten:
            return OUT_OF_SCOPE_RESPONSE, []
        if rewritten != search_query:
            logger.info("Query rewritten: %r → %r", search_query, rewritten)
        search_query = rewritten

    # 3. Truy xuất tài liệu
    with st.spinner("📚 Đang truy xuất tài liệu quy chế..."):
        retrieval_system = get_retrieval_system(cfg["db_dir"])
        prepared_context = prepare_chatbot_context(
            query=prompt,
            retrieval_system=retrieval_system,
            top_k=cfg["top_k"],
            retrieval_query=search_query,
        )

    if prepared_context is None:
        return NO_CONTEXT_RESPONSE, []

    # 4. Sinh câu trả lời (streaming)
    retrieved_chunks: list[dict] = prepared_context.docs
    user_message = build_chatbot_answer_prompt(
        query=prompt,
        context=prepared_context.context,
        reference_answer=prepared_context.reference_answer,
    )
    st.session_state["_answer_streamed"] = True
    answer: str = st.write_stream(
        stream_pipeline(pipeline, tokenizer, system=SYSTEM_PROMPT_RAG, user=user_message)
    ).strip()

    # Gắn cảnh báo nếu độ tin cậy thấp (ít chunks được truy xuất)
    if len(retrieved_chunks) < 2:
        answer += LOW_CONFIDENCE_SUFFIX

    return answer, retrieved_chunks


def _handle_fallback_mode(prompt: str, tokenizer, pipeline) -> tuple[str, list[dict]]:
    """Chế độ không có tài liệu — Qwen trả lời từ kiến thức chung."""
    st.session_state["_answer_streamed"] = True
    answer: str = st.write_stream(
        stream_pipeline(pipeline, tokenizer, system=SYSTEM_PROMPT_FALLBACK, user=prompt)
    ).strip()
    return answer, []


# ═══════════════════════════════════════════════════════════════════════════════
# Main app
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="UNETI – Tra cứu Quy chế & Công tác Sinh viên",
    page_icon="🎓",
    layout="wide",
)

_init_session_state()
cfg = _load_sidebar_config()

# ── Header ──────────────────────────────────────────────────────────────────────
left, right = st.columns([1, 6])
with left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=120)
with right:
    st.title("UNETI RAG Chatbot")
    st.caption(
        "Hỗ trợ tra cứu **Quy chế Đào tạo** và **Công tác Sinh viên** "
        "tại Trường Đại học Kinh tế - Kỹ thuật Công nghiệp."
    )

if cfg["device"].type == "CPU":
    st.warning("⚠️ Đang chạy trên CPU. Tốc độ phản hồi có thể chậm hơn bình thường.")

# ── Lịch sử chat ────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 Nguồn tham chiếu"):
                render_sources(msg["sources"])

# ── Xử lý input ─────────────────────────────────────────────────────────────────
if prompt := st.chat_input(
    "Nhập câu hỏi về quy chế đào tạo, công tác sinh viên, học bổng, điểm rèn luyện, chuẩn đầu ra..."
):
    st.session_state["_answer_streamed"] = False
    st.session_state.messages.append(make_message("user", prompt))
    persist_current_session()

    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_chunks: list[dict] = []
    answer = ""

    with st.chat_message("assistant"):
        try:
            # ── Smalltalk ────────────────────────────────────────────────────
            if is_smalltalk(prompt):
                answer = build_smalltalk_response(prompt)
                st.markdown(answer)

            # ── Chặn câu hỏi về trường/tổ chức khác UNETI ───────────────────
            elif is_out_of_uneti_scope(prompt):
                answer = OUT_OF_SCOPE_RESPONSE
                st.markdown(answer)

            # ── Các chế độ hỏi đáp ──────────────────────────────────────────
            else:
                with st.spinner(f"⚙️ Đang nạp mô hình trên {cfg['device'].type}..."):
                    tokenizer, pipeline = get_local_llm(cfg["local_model"])

                if cfg["chat_mode"] == MODE_RETRIEVAL:
                    answer, retrieved_chunks = _handle_retrieval_mode(
                        prompt, cfg, tokenizer, pipeline
                    )
                    # Nếu hàm trả về chuỗi tĩnh (OUT_OF_SCOPE / NO_CONTEXT)
                    if not st.session_state.get("_answer_streamed"):
                        st.markdown(answer)
                else:
                    answer, _ = _handle_fallback_mode(prompt, tokenizer, pipeline)

        except RuntimeError as exc:
            logger.error("Runtime error: %s", exc, exc_info=True)
            answer = f"❌ Lỗi mô hình: {exc}"
            st.markdown(answer)
        except Exception as exc:
            logger.error("Unexpected error: %s", exc, exc_info=True)
            answer = f"❌ Lỗi hệ thống: {exc}"
            st.markdown(answer)

        # ── Hiển thị nguồn tham chiếu ────────────────────────────────────────
        source_rows = chunks_to_source_rows(retrieved_chunks)
        if cfg["chat_mode"] == MODE_RETRIEVAL and source_rows:
            with st.expander("📎 Nguồn tham chiếu"):
                render_sources(source_rows)

    st.session_state.messages.append(
        make_message("assistant", answer, sources=source_rows)
    )
    persist_current_session()
