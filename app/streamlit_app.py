from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import NamedTuple

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.prompts import (
    NO_CONTEXT_RESPONSE,
    SYSTEM_PROMPT_QWEN_ONLY,
    SYSTEM_PROMPT_QUERY_REWRITE,
    SYSTEM_PROMPT_RAG,
    build_query_rewrite_message,
    build_rag_user_message,
)
from core.config import CHROMA_DIR, DEFAULT_LOCAL_LLM, chunk_json_dirs


LOGO_PATH = PROJECT_ROOT / "app" / "logo" / "UNETI_Logo.png"
MODE_RETRIEVAL = "Qwen + Retrieval"
MODE_QWEN_ONLY = "Qwen only"
CHAT_MODES = [MODE_RETRIEVAL, MODE_QWEN_ONLY]


class DeviceInfo(NamedTuple):
    type: str
    name: str


class SourceRow(NamedTuple):
    chunk_id: str
    source: str
    preview: str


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


def _call_pipeline(pipeline, tokenizer, system: str, user: str) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    outputs = pipeline(prompt)
    return outputs[0]["generated_text"].strip(" -:\n\t")


def rewrite_query(raw_query: str, pipeline, tokenizer) -> str:
    return _call_pipeline(
        pipeline,
        tokenizer,
        system=SYSTEM_PROMPT_QUERY_REWRITE,
        user=build_query_rewrite_message(raw_query),
    )


def ask_qwen_only(query: str, pipeline, tokenizer) -> str:
    return _call_pipeline(
        pipeline,
        tokenizer,
        system=SYSTEM_PROMPT_QWEN_ONLY,
        user=query,
    )


def ask_with_context(
    query: str,
    retrieved_chunks: list[dict],
    pipeline,
    tokenizer,
) -> str:
    if not retrieved_chunks:
        return NO_CONTEXT_RESPONSE
    user_message = build_rag_user_message(query, retrieved_chunks)
    return _call_pipeline(
        pipeline,
        tokenizer,
        system=SYSTEM_PROMPT_RAG,
        user=user_message,
    )


def retrieve_chunks(*args, **kwargs):
    from pipelines.chatbot import retrieve_for_chat

    return retrieve_for_chat(*args, **kwargs)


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
        st.caption("Khong co tai lieu nao duoc truy xuat.")
        return
    for row in rows:
        st.markdown(f"- `{row.chunk_id}` | `{row.source}`")
        st.caption(row.preview)


st.set_page_config(page_title="UNETI RAG Chatbot", layout="wide")
device = DeviceInfo("UNKNOWN", "Chua kiem tra")

with st.sidebar:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width="stretch")

    st.header("Cau hinh")
    st.success(f"Thiet bi: {device.name}")

    chat_mode = st.radio("Che do hoi dap", options=CHAT_MODES, index=0)
    db_dir = st.text_input("Chroma DB", value=str(CHROMA_DIR))
    local_model_id = st.text_input("Qwen model", value=DEFAULT_LOCAL_LLM)
    top_k = st.slider("Top K retrieval", min_value=1, max_value=5, value=3)
    use_query_rewrite = st.toggle(
        "Viet lai cau hoi truoc khi tim kiem",
        value=True,
        help="Cai thien retrieval voi cac cau hoi mo ho hoac khau ngu.",
    )

    if st.button("Xoa lich su chat"):
        st.session_state.pop("messages", None)
        st.rerun()

    ngrok_result = setup_ngrok(os.environ.get("NGROK_AUTH_TOKEN", ""))
    if ngrok_result:
        if ngrok_result.startswith("ERROR:"):
            st.warning(f"Ngrok loi: {ngrok_result[6:]}")
        else:
            st.success(f"Public URL: {ngrok_result}")

left, right = st.columns([1, 6])
with left:
    if LOGO_PATH.exists():
        st.image(str(LOGO_PATH), width=120)
with right:
    st.title("UNETI RAG Chatbot")
    st.caption("Tu van hoc vu voi hai che do: Qwen only va Qwen + Retrieval.")

if device.type == "CPU":
    st.warning("Dang chay tren CPU. Toc do co the cham.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Nguon tham chieu"):
                render_sources(message["sources"])


if prompt := st.chat_input("Nhap cau hoi ve quy che, hoc vu, chuan dau ra..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    retrieved_chunks: list[dict] = []
    source_rows: list[SourceRow] = []
    answer = ""

    with st.chat_message("assistant"):
        try:
            device = detect_device()
            with st.spinner(f"Dang nap Qwen tren {device.type}..."):
                tokenizer, pipeline = get_local_llm(local_model_id)

            if chat_mode == MODE_RETRIEVAL:
                search_query = prompt
                if use_query_rewrite:
                    with st.spinner("Dang phan tich cau hoi..."):
                        search_query = rewrite_query(prompt, pipeline, tokenizer)

                with st.spinner("Dang tim kiem tai lieu lien quan..."):
                    retrieval_system = get_retrieval_system(db_dir)
                    retrieved_chunks = retrieve_chunks(
                        query=search_query,
                        retrieval_system=retrieval_system,
                        top_k=top_k,
                    )

                with st.spinner("Dang tong hop cau tra loi..."):
                    answer = ask_with_context(prompt, retrieved_chunks, pipeline, tokenizer)
            else:
                with st.spinner("Dang sinh cau tra loi..."):
                    answer = ask_qwen_only(prompt, pipeline, tokenizer)

        except RuntimeError as exc:
            answer = f"Loi model: {exc}"
        except Exception as exc:
            answer = f"Loi he thong: {exc}"

        st.markdown(answer)

        source_rows = chunks_to_source_rows(retrieved_chunks)
        if chat_mode == MODE_RETRIEVAL:
            with st.expander("Nguon tham chieu"):
                render_sources(source_rows)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": source_rows}
    )
