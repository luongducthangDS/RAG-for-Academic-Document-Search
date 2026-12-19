# Tasks

## Đã xong (đến 2026-09-26)
- [x] Pipeline PDF → Markdown → chunk → Chroma + BM25, hybrid + RRF + rerank, Streamlit, CLI, eval retrieval + RAGAS, Docker

## Tiếp theo (lần lượt từ trên xuống)
- [ ] **S0 Hoàn thiện sản phẩm dùng thử (user yêu cầu 19/12, ưu tiên trên mọi việc khác)** Hiện là Streamlit: thay bằng FastAPI + HTML/JS cho demo public, giữ Streamlit cho dùng nội bộ nếu cần; bật lại XSRF; bộ tài liệu mẫu công khai. Yêu cầu chung: FastAPI + HTML/JS thuần (không Streamlit cho demo public), giao diện tiếng Việt, dùng được ở 390 px, chạy được không cần khoá API trả tiền (thiếu khoá thì chế độ demo dùng model/dữ liệu mở hoặc kết quả đã chạy, ghi rõ trên giao diện), có dữ liệu mẫu bấm là chạy, không lưu dữ liệu người dùng. Test API bằng TestClient; mở bằng Playwright, xem console, chụp ảnh vào `docs/img/`. Đích deploy: Render free (512 MB RAM, 0,1 CPU, ngủ sau 15 phút, khởi động lại ~1 phút): app phải chạy dưới 512 MB, đo RAM bằng `docker run --memory=512m` rồi ghi số vào README. Dockerfile đọc biến `$PORT` để cùng image chạy được trên Render, Cloud Run, Koyeb, Railway; có `/healthz`. README: mục "Dùng thử" đặt link demo cloud ở đầu (để `TODO: link` tới khi deploy) và ảnh chụp; không hướng dẫn người dùng cuối chạy local. Khoá API (nếu có) chỉ đọc từ biến môi trường của nền tảng. Deploy thật, tạo tài khoản, push là việc user (hoặc phiên ban ngày được user cho phép) làm, không phải bộ chạy đêm.
- [ ] Quyết định có giữ `app/chat_history/` trong git không (18 file log hội thoại); nếu không: đưa vào `.gitignore` và `git rm --cached`
- [ ] Bật lại XSRF protection trong `.streamlit/config.toml` hoặc ghi lý do tắt
- [ ] Chạy lại RAGAS và ghi `source/ragas_evaluation_summary.csv` (file trong repo đang rỗng), đưa số vào README
- [ ] Push 3 commit local (theo yêu cầu user)
