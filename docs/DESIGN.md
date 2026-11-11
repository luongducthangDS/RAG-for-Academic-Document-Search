# Design

## UI (Streamlit, `app/streamlit_app.py`)
- `st.set_page_config(page_title="UNETI – Tra cứu Quy chế & Công tác Sinh viên", page_icon="🎓", layout="wide")`.
- Theme mặc định của Streamlit; không có CSS tuỳ chỉnh hay màu riêng.
- Sidebar: chọn chế độ (`Qwen + Retrieval` / `Qwen only`) và cấu hình truy xuất. (unverified: danh sách tuỳ chọn cụ thể)
- Mỗi câu trả lời kèm danh sách nguồn tham chiếu. Giao diện tiếng Việt.

## Đầu ra đánh giá
- Retrieval: bảng metric trên terminal + biểu đồ `source/retrieval_evaluation_chart*.png`.
- RAGAS: `source/ragas_evaluation_samples.jsonl`, `_details.csv`, `_summary.csv`; phân tích lỗi `source/ragas_error_analysis.{csv,md}`.
