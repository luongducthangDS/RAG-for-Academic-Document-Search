# Architecture

## Stack
Python 3.12 · Streamlit · LangChain + Chroma · sentence-transformers (BAAI/bge-m3, bge-reranker-v2-m3) · rank-bm25 · transformers + PyTorch (Qwen/Qwen2.5-3B-Instruct) · Docling · Google Gemini API (scan OCR, làm sạch, sinh câu trả lời ở CLI/eval) · RAGAS · Docker.

## Thư mục (chính)
```
scripts/          trích xuất PDF → Markdown, chunk, build Chroma, run_evaluate.py, run_ragas_evaluate.py
pipelines/retrieval/service.py     hybrid BM25 + dense, RRF, rerank
pipelines/vectorstore/             build/load Chroma
pipelines/evaluation/              service.py (retrieval eval), error_analysis.py
core/                              cấu hình, LLM, tiện ích (unverified: nội dung chi tiết)
app/streamlit_app.py               chatbot, sidebar cấu hình, hiển thị nguồn
app/chat_history/                  log hội thoại JSON (đang được commit)
source/                            PDF, Markdown, câu hỏi ground truth, chroma_db, kết quả RAGAS
```

## Luồng
```
PDF → Markdown → chunks ─┬→ Chroma (bge-m3) → dense ─┐
                         └→ BM25 → sparse ───────────┴→ RRF → reranker → top-k → Qwen/Gemini → câu trả lời + nguồn
```
