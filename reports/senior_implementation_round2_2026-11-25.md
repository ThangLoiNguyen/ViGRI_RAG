# Báo cáo cải tiến Senior AI/ML/LLM+RAG – vòng 2

Ngày: 2026-11-25

## Phạm vi và nguyên tắc

- Chỉ sử dụng corpus phát triển 110 workbook.
- Không đọc, train, tune, calibrate hoặc chọn prompt/ngưỡng theo ba file `test_file`.
- Không giả mạo chữ ký chuyên gia cho `GOLD_AUDIT_QUEUE.csv`.
- Không tự tạo hard-negative khi chưa có quyết định `REJECT`, reviewer và lý do được kiểm tra độc lập.

## Cải tiến đã triển khai

### 1. Structured output có contract

- Dùng JSON Schema động theo candidate của từng block thay cho JSON mode chung.
- Schema yêu cầu đầy đủ level, codes, evidence, assessment từng candidate, decision, confidence và reason.
- Candidate code bị khóa theo danh sách thực tế; giới hạn độ dài/số evidence để tránh output phình lớn.
- Schema hash và runtime-contract version nằm trong cache key; cache cũ/sai không được tái sử dụng.
- Tăng context lên 16K và output budget lên 4K.
- Nếu Ollama trả `done_reason=length`, pipeline fail-closed và retry/fallback, không cố sửa hoặc hoàn thiện JSON bị cắt.
- Output mỗi block ghi `structured_output_attempts` và `structured_output_failures`.

### 2. Telemetry LLM

`evaluate_llm` hiện báo cáo:

- tổng attempts;
- tổng parse/runtime failures;
- failure rate theo attempt;
- số block phải fallback sau lỗi.

Điều này phân biệt “pipeline không sập” với “LLM thực sự trả output hợp lệ”.

### 3. Gold Audit priority queue

Tạo `data/qa/GOLD_AUDIT_PRIORITY.csv` từ queue gốc, baseline held-out và taxonomy audit.
Worklist chỉ sắp xếp ưu tiên, không sửa adjudication.

| Priority | Số dòng |
|---|---:|
| Critical | 26 |
| High | 550 |
| Medium | 375 |
| Low | 1.527 |

- Tổng: 2.478 dòng.
- Adjudication vẫn trống: 2.478/2.478.
- 2.236 nhóm code-target duy nhất.
- 242 dòng lặp có thể giảm công sau khi reviewer xác nhận representative có ngữ cảnh tương đương.

Ưu tiên đầu tiên gồm lỗi evidence, rule conflict ở mã F1 thấp và mã rất ít support. Không tự lan truyền quyết định
giữa các dòng trùng vì cùng câu chưa chắc cùng ngữ cảnh báo cáo.

## Kết quả structured-output trước và sau

| Chỉ số | Schema ban đầu, budget cũ | Contract/budget mới |
|---|---:|---:|
| Attempts | 9 | 8 |
| Failures | 2 | 0 |
| Failure rate | 22,2% | 0% |
| Block fallback do lỗi | 1 | 0 |
| ENV F1 | 0,875 | 0,875 |
| Multi-label precision | 1,000 | 1,000 |
| Multi-label recall | 0,462 | 0,538 |
| Multi-label F1 | 0,632 | 0,700 |
| Exact-match disclosure | 0,200 | 0,200 |
| Candidate chứa đủ truth | 1,000 | 1,000 |
| Mean wall-time/block qua filter | 68,2 giây | 65,2 giây |

Smoke sample chỉ có 13 block, trong đó 5 disclosure block. Kết quả đủ chứng minh regression kỹ thuật đã được sửa,
nhưng không đủ để suy rộng chất lượng thống kê.

Block từng bị cắt hai lần (`STK_2022_BCTN_block_000542`) đã trả JSON hợp lệ ngay attempt đầu. Hậu kiểm giữ GRI 303-2,
GRI 306-2 và loại GRI 301-2/302-4 vì không đủ yêu cầu disclosure. Output đa nhãn vẫn bắt buộc duyệt.

## Kiểm định full baseline và release gate

| Chỉ số | Kết quả | Readiness target | Trạng thái |
|---|---:|---:|---|
| Environment F1 | 0,801 | 0,800 | Đạt |
| Environment recall | 0,863 | 0,850 | Đạt |
| Multi-label micro-F1 | 0,527 | 0,600 | Chưa đạt |
| Exact-match disclosure | 0,462 | 0,500 | Chưa đạt |
| Fused candidate recall | 0,957 | 0,950 | Đạt |

- `non_regression_pass = true`
- `readiness_pass = false`

Structured-output đã ổn định hơn nhưng không thay đổi hạn chế nền của classifier/gold data. Dự án vẫn ở mức demo/research
prototype có human-in-the-loop, chưa production-ready.

## Kiểm tra toàn project

- Pytest: 46/46 đạt.
- Compile: đạt.
- `pip check`: không có dependency hỏng.
- Streamlit AppTest: 0 exception, 0 error, uploader render đúng.
- Taxonomy strict: 24 mã runtime, 23 mã có quan sát; GRI 308-2 là zero-shot bắt buộc duyệt.
- External holdout guard tiếp tục áp dụng cho dataset builder, split, evaluator và training/calibration knowledge.

## Việc cần người dùng/chuyên gia thực hiện

1. Mở `GOLD_AUDIT_PRIORITY.csv`, lọc `duplicate_representative=TRUE`, duyệt Critical trước rồi High.
2. Điền `ACCEPT/REJECT/UNCERTAIN`, reviewer và review_note. Không dùng tên reviewer AI như chữ ký chuyên gia.
3. Chỉ apply sang shadow corpus; chạy baseline, cross-validation và release gate trước khi promote.
4. Không dùng ba file giao diện làm feedback training hoặc chọn threshold, kể cả khi chạy demo nhiều lần.

