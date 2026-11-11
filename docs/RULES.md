# Rules

## Bất biến
- Câu trả lời ở chế độ Retrieval phải dựa trên ngữ cảnh truy xuất và hiện nguồn; không trả lời khi không có ngữ cảnh liên quan. (unverified: hành vi hiện tại khi không có ngữ cảnh)
- Số liệu đánh giá trong README/CV phải lấy từ file kết quả trong `source/`, chạy lại được bằng script.

## Quy ước
- Python 3.12 (khác các dự án Python 3.11 khác trong thư mục).
- Gemini xoay nhiều API key khi hết quota; khoá chỉ nằm trong `.env`.
- Qwen local chạy chậm trên CPU; eval end-to-end dùng `--backend gemini`.

## AI không bao giờ được
- Commit `.env`, khoá API, hoặc thêm log hội thoại mới của người dùng thật vào git.
- Bật deploy công khai với `enableXsrfProtection = false` mà không hỏi user.
- Push khi user chưa yêu cầu.
