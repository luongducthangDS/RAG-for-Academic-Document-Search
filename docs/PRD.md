# PRD: RAG for Academic Document Search (UNETI)

## Bài toán
Sinh viên Trường ĐH Kinh tế - Kỹ thuật Công nghiệp (UNETI) cần tra cứu nhanh quy chế, quy định, chuẩn đầu ra từ tài liệu chính thức (PDF text và PDF scan), có nguồn tham chiếu, không bị mô hình tự bịa.

## Người dùng
- Sinh viên, cán bộ công tác sinh viên (chatbot Streamlit).
- Người đọc CV/portfolio (commit "ban final Projects for CV").

## Mục tiêu
1. Pipeline đầy đủ PDF → Markdown (Docling; Gemini Vision cho bản scan) → chunk → Chroma (bge-m3) + BM25.
2. Hybrid retrieval + RRF + rerank bge-reranker-v2-m3; câu trả lời bằng Qwen2.5-3B local (hoặc Gemini ở CLI/eval), luôn hiện nguồn.
3. Hai chế độ để so sánh: `Qwen + Retrieval` và `Qwen only`.
4. Đánh giá retrieval (ground truth) và end-to-end bằng RAGAS, có phân tích lỗi định tính.

## Không làm
- Tài liệu ngoài phạm vi học vụ UNETI.
- Quản lý người dùng / phân quyền.
