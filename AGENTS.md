# RAG-for-Academic-Document-Search: agent notes

Chatbot RAG tra cứu quy chế học vụ UNETI: Docling/Gemini Vision → Chroma (bge-m3) + BM25 → RRF → bge-reranker → Qwen2.5-3B, giao diện Streamlit.

Đọc trước khi làm: [docs/RULES.md](docs/RULES.md) > [docs/PRD.md](docs/PRD.md) > [ARCHITECTURE](docs/ARCHITECTURE.md), [DESIGN](docs/DESIGN.md), [TASKS](docs/TASKS.md), [PROGRESS](docs/PROGRESS.md).

## Trạng thái (2026-11-11)
- Chạy đủ pipeline; 3 commit local chưa push. Chưa có số RAGAS tổng hợp trong repo. Chi tiết ở `docs/PROGRESS.md`.
- Việc tiếp theo: mục đầu tiên chưa tick trong `docs/TASKS.md`.

## Gotchas
- Python 3.12. Qwen local trên CPU rất chậm; eval dùng `--backend gemini`.
- PDF scan cần Gemini Vision (xoay nhiều key khi gặp quota).
- `source/chroma_db` phải build trước khi chạy app (README mục "Không tìm thấy Chroma DB").
