# Expert audit ViGRI-RAG — 24/11/2026

## Phạm vi và nguyên tắc đánh giá

- Gold để đối chiếu: ba workbook trong `test_file` (DPM 2024, TLG 2021, VGT 2023).
- TLG có cache LLM cho toàn bộ 59 block qua bộ lọc hiện tại, vì vậy có thể replay hậu kiểm mới mà không gọi lại model.
- DPM LLM chỉ có 50 block cũ trong khi baseline hiện tại lọc hơn 300 block; không dùng run này để kết luận recall.
- VGT chưa có output LLM đầy đủ; chỉ có baseline.
- Metric với gold đo mức độ đồng thuận nhãn, không phải chân lý tuyệt đối. Các block tranh luận được tách thành hàng đợi adjudication.

## Cải tiến đã triển khai

1. UI đổi tên score thành **Mức tin cậy sau hậu kiểm (không phải xác suất)**.
2. Bổ sung **Ưu tiên duyệt**: Cao / Trung bình / Thấp. Mọi cảnh báo, zero-shot hoặc score < 0,60 đều là Cao.
3. Lý do hiển thị đã ghép thêm trace hậu kiểm, tránh trường hợp lý do ban đầu nói một tập mã nhưng nhãn cuối đã bị loại bớt.
4. Phục hồi tối đa một disclosure bị LLM bỏ sót khi tất cả điều kiện cùng đúng:
   - là top-1 baseline;
   - baseline >= 0,85;
   - thuộc nhánh khác các mã đã chọn;
   - có evidence trong target;
   - vượt cổng yêu cầu disclosure;
   - kết quả luôn bắt buộc duyệt.

Trường hợp TLG `000980` nhờ đó được khôi phục `GRI 303-1` bên cạnh `GRI 302-4`.

## Kết quả replay TLG sau cải tiến

### Môi trường end-to-end

| TP | FP | FN | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 37 | 0 | 8 | 1,000 | 0,822 | 0,902 |

Sáu trong tám FN là heading/nội dung phát triển bền vững hoặc kinh doanh chung được gold đánh `is_environmental=true`; cần adjudication thay vì ép model học theo.

### Disclosure end-to-end

| TP | FP | FN | Precision | Recall | Micro-F1 | Exact trên 18 block gold disclosure |
|---:|---:|---:|---:|---:|---:|---:|
| 19 | 6 | 6 | 0,760 | 0,760 | 0,760 | 10/18 |

Trước khi phục hồi mã thứ hai, micro-F1 là 0,735. Thay đổi mới tăng recall mà không tăng FP trên TLG.

### Mã yếu cần ưu tiên

| Mã | TP | FP | FN | Precision | Recall | Nhận định |
|---|---:|---:|---:|---:|---:|---|
| GRI 306-2 | 1 | 2 | 4 | 0,33 | 0,20 | Lỗi lớn nhất: nhầm chi phí xử lý môi trường với quản lý chất thải; bỏ sót biện pháp giảm/tái sử dụng. |
| GRI 302-4 | 3 | 2 | 1 | 0,60 | 0,75 | Còn tranh luận về việc biện pháp không có lượng giảm có đủ disclosure hay không. |
| GRI 303-1 | 1 | 1 | 0 | 0,50 | 1,00 | Đã khôi phục recall; cần giảm FP trên block đa chủ đề. |
| GRI 301-2 | 0 | 1 | 0 | 0,00 | - | Block nhựa phế liệu 15% có cơ sở chuyên môn nhưng gold không gán; cần adjudication. |

Các mã `301-1`, `303-2`, `303-3`, `303-5`, `305-5`, `306-4`, `307-1` đều đúng toàn bộ trên TLG, nhưng support rất nhỏ nên không được suy rộng thành kết luận chung.

## Audit DPM LLM: run 50 block không đủ điều kiện đánh giá

- 50 block được xử lý không chứa gold disclosure nào, trong khi toàn file có 23 lượt nhãn.
- Model sinh hai mã `GRI 302-1`, `GRI 302-4` ở block `000515`; gold không có mã, nhưng nội dung thực tế nêu kết quả tiết kiệm năng lượng 284 tỷ đồng. `GRI 302-4` có cơ sở; `GRI 302-1` không có lượng năng lượng vật lý và nên bị loại.
- Các false ENV `000476`, `000539`, `000570`, `000618` chủ yếu do context lây sang target. Evidence gate hiện tại đã được thiết kế để hạ các block này về NONE.
- Block `000383` (bể chứa nước rửa bụi) là bất đồng gold hợp lý cần chuyên gia môi trường xác nhận.

Không được báo cáo precision/recall LLM end-to-end từ run 50 block này. Cần chạy lại với `max_blocks=0`.

## Baseline và khả năng tổng quát

Benchmark company-held-out chứng minh nút thắt không nằm ở retriever:

- Environment test F1: 0,8007.
- Disclosure micro-F1: 0,5215.
- Macro-F1: 0,3631.
- Exact match trên disclosure block: 0,4645.
- Candidate recall@7: 0,9569.

Candidate có gold phần lớn thời gian, nhưng classifier/reranker quyết định mã cuối còn yếu. Không nên tăng thêm candidate; cần tập trung reranking, hard negative và phân loại phân cấp.

## Audit chất lượng gold trên 140.029 block

Cổng yêu cầu hiện tại không xác nhận được 925/2.478 lượt nhãn gold (37,3%). Đây là **hàng đợi audit**, không phải kết luận 925 nhãn sai.

Nguyên nhân quan sát được:

1. Block bị tách khỏi header/đơn vị, làm target thiếu phạm vi hoặc đơn vị.
2. Gold dùng policy rộng hơn thư viện, ví dụ gán disclosure cho hoạt động/kiểm kê chưa có số liệu bắt buộc.
3. Regex cổng còn thiếu biến thể bảng/OCR và tiếng Anh.
4. Một số gold có khả năng nhầm yêu cầu GRI, ví dụ lượng chất thải được thu gom/xử lý bị coi là lượng phát sinh.

Tỷ lệ xung đột cao nhất: `GRI 302-3` 95,5%, `301-3` 91,7%, `305-1` 89,8%, `305-2` 81,6%, `305-3` 80,0%, `306-5` 76,9%, `306-3` 75,0%, `301-1` 73,9%.

Tỷ lệ thấp hơn: `307-1` 7,7%, `306-2` 14,1%, `306-1` 15,9%, `303-2` 17,7%, `306-4` 18,2%.

Vì vậy cổng chỉ được áp dụng cho output LLM và gắn cờ duyệt; không áp cứng lên baseline đã tune trên validation và không tự động sửa gold.

## Kiểm duyệt score và cờ review

Trên TLG output trước replay cuối:

- ECE xấp xỉ 0,09–0,12 tùy định nghĩa exact (môi trường + standard + disclosure).
- Nhóm 0,50–0,59 có exact accuracy thấp hơn score trung bình, nên không được coi là xác suất.
- Block không bị cờ duyệt chỉ có khoảng 3,6% lỗi trên TLG; block bị cờ có hơn 50% không exact. Cờ review có giá trị xếp hạng rủi ro.
- Trên baseline, cờ review phân tách kém hơn và coverage quá cao; cần policy riêng thay vì dùng chung với LLM.

## Thứ tự cải tiến tiếp theo

1. Adjudicate trước 4 họ lỗi TLG: `306-2`, `302-4`, `303-1`, `301-2`.
2. Ghép block số ngắn với header/đơn vị và block cha trước khi gán nhãn; evidence vẫn phải chỉ rõ phần nào đến từ target/context.
3. Tạo gold calibration 500–1.000 block, hai annotator + adjudication; calibration trên validation, chỉ báo cáo trên test khóa.
4. Calibrate environment và disclosure riêng; với disclosure dùng per-label hoặc theo nhánh, báo ECE/Brier/coverage-risk.
5. Bổ sung hard negative cho `306-2` (chi phí xử lý môi trường), `302-4` (tiết kiệm chi phí không phải lượng năng lượng), `308` (chuỗi cung ứng chung), `307` (tuân thủ doanh nghiệp không phải môi trường).
6. Chạy lại DPM và VGT với `max_blocks=0`; không dùng run giới hạn để tuyên bố chất lượng.

## Xác minh kỹ thuật

- `pytest -q`: 31 passed.
- Streamlit AppTest: 0 exception; `max_blocks` mặc định 0.
- Replay TLG dùng cache đúng model/prompt, không thay đổi raw response của LLM.
