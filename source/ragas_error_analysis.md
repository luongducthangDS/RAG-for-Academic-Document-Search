# RAG Error Analysis

## Overview

- Total samples: 100
- Error samples: 13
- Pass samples: 87

## Error Distribution

- retrieval_miss_light: 6
- wrong_regulation_source: 3
- factual_error_after_retrieval_miss: 1
- hallucination_after_retrieval_miss: 1
- off_target_answer: 1
- retrieval_miss_severe: 1

## Representative Cases

### retrieval_miss_light

- Question: Quy định về ngoại ngữ tiếng Anh QD-853 áp dụng cho đối tượng sinh viên nào và từ khóa bao nhiêu?
  Topic: Ngoại ngữ (QD-853) - Phạm vi áp dụng
  Reason: Context truy xuat khong giao voi context tham chieu, nhung cau tra loi van gan dung noi dung.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: qd-853-2592023-20240826115209-e.md
  Response: Quy định về ngoại ngữ tiếng Anh QD-853 áp dụng cho đối tượng sinh viên hệ đại học chính quy không chuyên ngữ từ khóa 14 tuyển sinh năm 2020 trở về sau.
  Reference: Quy định áp dụng đối với sinh viên đại học chính quy không chuyên ngữ từ khóa 14 tuyển sinh năm 2020 trở về sau

- Question: Tiêu chuẩn về kết quả rèn luyện để được xét học bổng KKHT là gì?
  Topic: Học bổng - Tiêu chuẩn xét
  Reason: Context truy xuat khong giao voi context tham chieu, nhung cau tra loi van gan dung noi dung.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: 5.QĐ-748-20.10.2018.-Quy-định-về-học-bổng-khuyến-khích-học-tập-đối-với-sinh-viên-Trường-Đại-học-Kinh-tế-Kỹ-thuật-Công-nghiệp.md
  Response: tiêu chuẩn về kết quả rèn luyện để được xét học bổng KKHT bao gồm:

- Xếp loại học bổng: Xuất sắc (đạt điểm RL loại Xuất sắc)
- Xếp loại học bổng: Giỏi (đạt điểm RL loại Tốt trở lên)
- Xếp loại học bổng: Khá (đạt điểm RL loại Khá trở lên)

Đây là các tiêu chí được quy định trong bảng quy đổi ở tài liệu số 3.
  Reference: Kết quả rèn luyện được xác định theo quy định hiện hành về đánh giá kết quả rèn luyện (thường yêu cầu từ loại Tốt trở lên)

- Question: Sinh viên tham gia các hoạt động tình nguyện, công tác xã hội có được cộng điểm rèn luyện không?
  Topic: Rèn luyện - Hoạt động tình nguyện
  Reason: Context truy xuat khong giao voi context tham chieu, nhung cau tra loi van gan dung noi dung.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: 4.-QD-747-20.10.2018.-Quy-chế-đánh-giá-điểm-rèn-luyện-của-sinh-viên.md
  Response: Đúng vậy, sinh viên tham gia các hoạt động tình nguyện, công tác xã hội sẽ được cộng điểm rèn luyện theo quy định sau:

- Tham gia tích cực các hoạt động công ích, tình nguyện, công tác xã hội, hiến máu nhân đạo...
  - Điểm cộng tối đa: 4
  Reference: Có, ý thức tham gia các hoạt động công ích, tình nguyện, công tác xã hội là tiêu chí để xác định điểm đánh giá về ý thức và kết quả chấp hành nội quy

### wrong_regulation_source

- Question: Sinh viên khóa K16 (2022-2026) được đánh giá chuẩn đầu ra chuyên môn bằng phương thức nào cho các học phần từ HK6 trở đi?
  Topic: Chuẩn đầu ra CTĐT - Phương thức K16
  Reason: Truy xuat sai van ban/nguon du lieu so voi cau hoi hoac chunk tham chieu.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: qd-853-2592023-20240826115209-e.md
  Response: Đối với sinh viên khóa K16 (tuyển sinh từ năm 2022 trở về trước), chuẩn đầu ra chuyên môn cho các học phần từ học kỳ 6 trở đi sẽ được đánh giá bằng điểm TOEIC Online. 

Cụ thể:

- Đối với các học phần bắt buộc (TA1, TA2, TA3, TA4):
  - Điểm đầu vào: Từ 200 đến 270 điểm
  - Điểm đầu ra: Từ 275 đến 500 điểm

Điểm này được quy định tại Phụ lục 1a trong Tài liệu Số 1.
  Reference: Từ HK6 trở đi (học kỳ 2 năm học 2024-2025 đến khi tốt nghiệp), K16 sử dụng kết quả bài thi cuối kỳ của các học phần cốt lõi (HP A) theo kế hoạch

- Question: Từ khóa K17 (2023-2027) trở đi, sinh viên được đánh giá chuẩn đầu ra chuyên môn theo phương thức nào?
  Topic: Chuẩn đầu ra CTĐT - Phương thức K17 trở đi
  Reason: Truy xuat sai van ban/nguon du lieu so voi cau hoi hoac chunk tham chieu.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: qd-853-2592023-20240826115209-e.md
  Response: Theo quy định trong Tài liệu Số 1 và Tài liệu Số 5, từ khóa K17 (từ năm 2023 trở đi), sinh viên được đánh giá chuẩn đầu ra chuyên môn theo phương thức:

1. Điểm TOEIC Online đạt yêu cầu quy định tại Phụ lục 1b (ví dụ: 275 điểm đối với khóa tuyển sinh từ năm 2022 trở về trước và 275 điểm đối với khóa tuyển sinh từ năm 2023 trở về sau).

2. Đối với các khóa học từ Tiếng Anh 2 đến Tiếng Anh 4, điểm đầu vào TOEIC Online sẽ xác định mức học phần mà sinh viên thuộc về:

   - Tiếng Anh 2: Điểm đầu vào TOEIC Online từ 350-420
   - Tiếng Anh 3: Điểm đầu vào TOEIC Online từ 425-495
   - Tiếng Anh 4: Điểm đầu vào TOEIC Online từ 500-570

Vui lòng lưu ý rằng, điểm đầu ra TOEIC Online được ghi chú trong Phụ lục 1b nhưng không được nêu cụ thể trong câu hỏi.
  Reference: Từ K17 trở đi, sinh viên được đánh giá trực tiếp bằng kết quả bài thi cuối kỳ của các học phần cốt lõi (HP A) theo kế hoạch, theo Quyết định 794/QĐ-ĐHKTKTCN ngày 17/9/2024

- Question: Trung tâm Ngoại ngữ và Tin học có vai trò gì trong việc tổ chức kiểm tra đánh giá chuẩn đầu vào tiếng Anh?
  Topic: Ngoại ngữ (QD-853) - Vai trò Trung tâm
  Reason: Truy xuat sai van ban/nguon du lieu so voi cau hoi hoac chunk tham chieu.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: qd670-ban-hanh-quy-dinh-ve-cdr-tin-hoc-20250915082744-e.md
  Response: Xin lỗi, tôi không tìm thấy quy định nào về vấn đề này trong hệ thống dữ liệu hiện tại.
  Reference: Trung tâm Ngoại ngữ và Tin học lập danh sách sinh viên dự kiểm tra, phối hợp với IIG Việt Nam và Khoa Công nghệ thông tin tổ chức kiểm tra tiếng Anh đầu vào cho sinh viên

### factual_error_after_retrieval_miss

- Question: Có mấy hình thức đánh giá khóa luận tốt nghiệp tại trường?
  Topic: Khóa luận tốt nghiệp - Hình thức đánh giá
  Reason: Khong truy xuat dung chunk tham chieu va cau tra loi them chi tiet sai/thieu nhat quan.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: 14.-QD-828-Qui-dinh-ve-viec-huong-dan-va-danh-gia-khoa-luan-tot-nghiep-doi-voi-sinh-vien-dai-hoc-chinh-quy-dao-tao-theo-he-thong-tin-chi.1-đã-chuyển-đổi.md
  Response: Tại Trường Đại học Kinh tế - Kỹ Thuật Công nghiệp, có hai hình thức đánh giá khóa luận tốt nghiệp:

1. **Chấm KLTN**: Điểm chấm KLTN do hai giảng viên chấm thống nhất theo thang điểm 10, làm tròn đến một chữ số thập phân. Trọng số của hình thức này là 60%.

2. **Lập Hội Đồng Đánh Giá KLTN**: Điểm chấm đánh giá KLTN (là điểm trung bình của các ủy viên hội đồng) theo thang điểm 10, làm tròn đến một chữ số thập phân. Trọng số của hình thức này cũng là 60%.
  Reference: Có 2 hình thức: chấm KLTN (Khoa, bộ môn lựa chọn hai giảng viên chấm độc lập) và lập hội đồng đánh giá KLTN (do Hiệu trưởng quyết định thành lập)

### hallucination_after_retrieval_miss

- Question: Hội đồng đánh giá kết quả rèn luyện cấp Khoa gồm những thành phần nào?
  Topic: Rèn luyện - Hội đồng đánh giá
  Reason: Khong truy xuat dung chunk tham chieu va cau tra loi suy doan sai thanh phan/chi tiet.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: 4.-QD-747-20.10.2018.-Quy-chế-đánh-giá-điểm-rèn-luyện-của-sinh-viên.md
  Response: Hội đồng đánh giá kết quả rèn luyện cấp Khoa gồm:

- Thành phần Hội đồng cấp khoa chưa được tài liệu tham khảo cung cấp chi tiết cụ thể. 

Nhưng từ thông tin có sẵn, chúng ta có thể suy đoán rằng:

- Hội đồng cấp khoa sẽ có một số thành phần quan trọng như:
  - Trưởng khoa chuyên môn
  - Trưởng Phòng Công tác sinh viên
  - Các cố vấn học tập

Vì vậy, mặc dù không có thông tin cụ thể về các thành phần khác, nhưng dựa trên vai trò và mối liên hệ giữa các bên trong quy trình đánh giá, có thể giả định rằng Hội đồng cấp khoa sẽ bao gồm ít nhất Trưởng khoa và Trưởng Phòng Công tác sinh viên.
  Reference: Hội đồng cấp Khoa gồm Trưởng khoa hoặc Phó trưởng khoa, Lớp trưởng các lớp, Bí thư Liên chi đoàn và các thành viên liên quan

### off_target_answer

- Question: Sinh viên cần đáp ứng tiêu chí gì về điểm TOEIC quốc tế để đạt chuẩn đầu ra tiếng Anh mức B1?
  Topic: Ngoại ngữ (QD-853) - TOEIC chuẩn B1
  Reason: Khong truy xuat dung bang quy doi tham chieu, cau tra loi lech trong tam cau hoi.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: qd-853-2592023-20240826115209-e.md | 03.-Bản-chuẩn-QD-740.-20.10.2018-Quy-dinh-ve-hoc-kiem-tra-va-CĐR-ngoai-ngu.md
  Response: Để đạt chuẩn đầu ra tiếng Anh mức B1, sinh viên cần đáp ứng một trong các tiêu chí sau:

a) Có bằng cử nhân cao đẳng, đại học ngành ngôn ngữ Anh;
b) Có chứng chỉ tiếng Anh quốc tế đạt mức B1 theo Khung năng lực ngoại ngữ 6 bậc (Khung NLNN 6 bậc), được cấp bởi các cơ sở đào tạo trong danh mục các Trường do Bộ Giáo dục và Đào tạo công bố (Phụ lục 4a, 4b, 4c).

Trong trường hợp cụ thể, nếu sinh viên đã hoàn thành khóa học từ năm 2023 trở đi, thì tiêu chí đạt chuẩn đầu ra tiếng Anh mức B1 sẽ là:

c) Có chứng chỉ ngoại ngữ tiếng Anh tối thiểu đạt mức B1 theo Khung NLNN 6 bậc, được quy định tại Thông tư số 01/2014/TT-BGDĐT ngày 24/01/2014 của Bộ Giáo dục và Đào tạo, do các đơn vị được Bộ Giáo dục và Đào tạo cho phép tổ chức thi, cấp chứng chỉ (Phụ lục 4a, 4b, 4c); hoặc

d) Sinh viên khóa 14 đạt từ 400 điểm trở lên trong bài thi TOEIC quốc tế.
  Reference: Điểm TOEIC quốc tế 450-595 điểm (Listening & Reading) tương đương trình độ B1 theo Khung CEFR

### retrieval_miss_severe

- Question: Quy trình xét học bổng KKHT gồm bao nhiêu bước và ai là đơn vị đầu mối?
  Topic: Học bổng - Quy trình xét
  Reason: Khong truy xuat dung cum chunk quy trinh tham chieu, nen cau tra loi bi thieu nhieu buoc.
  Metrics: precision=NA, recall=NA, faithfulness=NA, relevancy=NA, correctness=NA
  Sources: 5.QĐ-748-20.10.2018.-Quy-định-về-học-bổng-khuyến-khích-học-tập-đối-với-sinh-viên-Trường-Đại-học-Kinh-tế-Kỹ-thuật-Công-nghiệp.md
  Response: Quy trình xét học bổng KKHT gồm 5 bước chính:

1. Phòng Công tác Sinh viên là đơn vị đầu mối triển khai việc xét học bổng theo tiêu chuẩn quy định hiện hành trên hệ thống phần mềm và tổng hợp danh sách sinh viên các lớp được cấp học bổng KKHT trình Hiệu trưởng (hoặc phó Hiệu trưởng được ủy quyền) ký Quyết định cấp học bổng.

2. Phòng Tài chính Kế toán xác định quỹ học bổng KKHT dựa trên nguồn thu học phí hàng năm trình Hiệu trưởng (hoặc Phó Hiệu trưởng được ủy quyền) phê duyệt.

Bước 1 và Bước 2 đều được thực hiện bởi các phòng ban riêng biệt nhưng đều cần sự phối hợp chặt chẽ để đảm bảo quy trình xét học bổng diễn ra đúng quy định.
  Reference: Quy trình gồm 7 bước: chuẩn bị dữ liệu, kiểm tra dữ liệu, CVHT công bố danh sách, tổng hợp kết quả, họp hội đồng, ra quyết định và cấp phát học bổng. Phòng Công tác Sinh viên là đơn vị đầu mối
