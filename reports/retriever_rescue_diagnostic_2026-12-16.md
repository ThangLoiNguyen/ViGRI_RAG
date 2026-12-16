# Chẩn đoán khả năng retriever cứu nhãn baseline bỏ sót

Ngày chạy: 2026-12-16. Đây là chẩn đoán cuối trên company-held-out test với policy đã chọn từ validation; test không được dùng để chỉnh policy.

## Phương pháp

- “Baseline proposal” khớp runtime: tối đa 3 mã baseline có score từ 0.05, theo thứ tự score.
- Đo riêng số nhãn gold baseline proposal bỏ sót mà retriever có candidate; sau đó so với nhãn nằm trong candidate set fused sau giới hạn 8.
- Đây là candidate coverage, không phải chất lượng nhãn cuối của LLM.

## Kết quả

| Split | Recall baseline proposal | Nhãn baseline bỏ sót | Retriever tìm thấy trong số đó | Recall cứu của retriever | Recall sau fusion | Candidate trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 87.0% | 48 | 25/48 | 52.1% | 96.2% | 6.72 |
| Test | 89.5% | 57 | 26/57 | 45.6% | 97.4% | 6.77 |

Trên test, fusion tăng recall ứng viên thêm **7.9 điểm phần trăm** so với baseline proposal. Điều này xác nhận retriever có đóng góp bổ sung ngoài baseline. Tuy nhiên, mức cứu giảm từ 52.1% ở validation xuống 45.6% ở test; chưa thể kết luận mức này ổn định qua nhiều cohort công ty.

### Một số mã đáng chú ý trên test

| Mã | Support test | Baseline bỏ sót | Retriever cứu | Fused recall |
|---|---:|---:|---:|---:|
| GRI 304-3 (zero-shot) | 6 | 6 | 6 | 100.0% |
| GRI 303-5 | 14 | 12 | 3 | 57.1% |
| GRI 305-5 | 30 | 13 | 3 | 90.0% |
| GRI 306-1 | 12 | 4 | 4 | 100.0% |

Đây là bằng chứng phù hợp với mục tiêu retriever ở mã `GRI 304-3`, nhưng support chỉ có 6. Ngược lại, retriever còn yếu với `GRI 303-5` và `GRI 305-5`. Với mã không có test support, không thể tính recall hay kết luận hiệu quả.

## Queue kiểm duyệt nhãn hiếm

Sinh `data/qa/rare_label_adjudication_queue_2026-12-16.csv` chỉ từ **train split**. Sau khi rà false positive và siết cue, queue còn 34 gợi ý: GRI 302-2 (17), GRI 305-6 (6), GRI 304-3 (9), GRI 304-4 (1), GRI 304-1 (1). Không có dòng nào khớp bộ cue nghiêm ngặt của GRI 308-2. Mỗi dòng được đánh dấu `PENDING_EXPERT_REVIEW`; đây không phải nhãn mới, không được đưa vào training tự động. Chuyên gia cần xác nhận từng dòng trước khi tạo corpus release mới.

Queue dựa trên luật từ khóa nhiều cue để ưu tiên xem xét, nên vẫn có false positive và false negative. Không dùng nó để đo chất lượng model.

## Thay đổi và kiểm tra

- `vigri/evaluate.py`: báo cáo `baseline_label_recall`, số baseline miss, số miss được retriever cứu và recall rescue; có breakdown theo mã.
- `scripts/build_rare_label_review_queue.py`: tạo queue kiểm duyệt train-only, không tự gán nhãn.
- `.venv\Scripts\python.exe -m vigri.evaluate`: chạy lại grid trên validation và đánh giá test theo protocol hiện hành; policy được chọn vẫn flat top-5 + baseline fusion, cap 8.
- `.venv\Scripts\python.exe -m pytest -q`: 53 passed.

Model weights, taxonomy, KB cards và runtime retrieval policy không đổi trong lần này. Vì vậy chưa có tuyên bố rằng chất lượng phân loại cuối đã tăng; kết quả chính là chẩn đoán rõ hơn đóng góp retriever và tạo queue an toàn để chuyên gia adjudicate.
