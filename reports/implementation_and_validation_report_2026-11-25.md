# Báo cáo triển khai và kiểm định ViGRI_RAG — 25/11/2026

## Kết luận điều hành

Project chạy ổn định sau thay đổi: 39/39 test pass, dependency không xung đột, Streamlit render không có exception, taxonomy runtime giữ đúng 24 mã. Các thay đổi mới không làm thay đổi benchmark baseline và không làm giảm smoke benchmark RAG+LLM.

Tuy nhiên hệ thống chưa đủ điều kiện tuyên bố production-grade hoặc coi output là Gold chuyên gia. Điểm yếu chính hiện tại là recall đa nhãn ở tầng quyết định: trong smoke test, candidate chứa đủ nhãn thật ở 100% block disclosure nhưng exact-match của kết quả cuối chỉ đạt 20%. GRI 308-2 vẫn hoàn toàn zero-shot.

## Thay đổi đã triển khai

### 1. Phục hồi đa nhãn có kiểm soát

- Không còn chỉ kiểm tra top-1 baseline hoặc cấm mã cùng Standard.
- Xét từng candidate theo điểm giảm dần.
- Một mã chỉ được phục hồi khi đồng thời: nằm trong candidate, baseline >= 0,85, vượt ngưỡng riêng của mã, qua rule disclosure và có evidence nguyên văn trong target.
- Giới hạn tối đa hai mã phục hồi/block.
- Mọi mã phục hồi đều đặt `needs_review=True`, ưu tiên duyệt Cao và ghi rõ lý do.

Mục tiêu là giảm false negative đa nhãn mà không biến baseline thành bộ gán nhãn không kiểm soát.

### 2. Sửa semantics của confidence

- `confidence_method` đổi thành `risk_ranking_score_v2_not_probability`.
- Giao diện đổi tên cột thành “Điểm vận hành (không phải xác suất)”.
- Giao diện không hiển thị raw confidence hoặc công thức; raw value vẫn được giữ trong file chi tiết để audit kỹ thuật.
- Điểm này chỉ phục vụ xếp hạng kiểm duyệt, không được diễn giải là xác suất nhãn đúng.

### 3. Báo cáo LLM trung thực hơn

- Không còn gọi toàn bộ block sau filter là `llm_calls`.
- Báo cáo tách `llm_output`, `deterministic_or_baseline`, `environment_filter`.
- Bổ sung exact-match chỉ trên block có disclosure và tỷ lệ candidate chứa đủ toàn bộ nhãn thật.
- Giữ latency wall-time, đồng thời protocol ghi rõ cache có thể làm latency gần 0.

### 4. Provenance cho Gold/adjudication

- Khi apply adjudication, hệ thống tự sinh manifest SHA-256 cho samples nguồn, queue quyết định và corpus output.
- Manifest lưu decision counts, reviewer counts, số uncertain còn lại và release gate.
- Artifact luôn có `production_promoted=false` và trạng thái `shadow_candidate_not_independently_signed`; hệ thống không tự nhận review AI-assisted là chữ ký chuyên gia độc lập.
- Queue nguồn không bị ghi đè.

### 5. Kiểm thử mới

- Test phục hồi đồng thời nhiều mã, gồm hai mã cùng nhánh GRI 302.
- Test manifest có hash, reviewer provenance và không auto-promote.
- Tổng test tăng từ 37 lên 39.

## Kết quả kiểm định

### Baseline company-held-out test

| Chỉ số | Trước | Sau | Nhận định |
|---|---:|---:|---|
| ENV F2 | 0,8371 | 0,8371 | Không hồi quy |
| Multi-label micro-F1 | 0,5275 | 0,5275 | Không đổi; thay đổi mới nằm ở tầng LLM hậu kiểm |
| Multi-label macro-F1 | 0,3734 | 0,3734 | Còn thấp ở nhãn hiếm |
| Exact-match disclosure block | 0,4621 | 0,4621 | Chưa đủ mạnh |
| Fused candidate label recall | 0,9569 | 0,9569 | Retriever/candidate tốt |

Các nhãn có support test nhưng F1 bằng 0: GRI 301-3, GRI 303-4, GRI 306-3, GRI 306-5.

### RAG+LLM smoke test (13 block, cache)

| Chỉ số | Kết quả |
|---|---:|
| ENV F1 | 0,8750 |
| Multi-label micro-precision | 0,8750 |
| Multi-label micro-recall | 0,5385 |
| Multi-label micro-F1 | 0,6667 |
| Exact-match toàn sample | 0,6923 |
| Exact-match trên 5 block disclosure | 0,2000 |
| Candidate chứa đủ truth trên disclosure block | 1,0000 |
| Review rate | 0,4615 |

Kết quả nhãn không đổi so với smoke trước. Điều này cho thấy guard mới an toàn nhưng chưa được kích hoạt trong 13 block mẫu vì các mã bỏ sót không đạt đồng thời ngưỡng 0,85 + rule + evidence. Candidate recall 1,0 nhưng exact-match 0,2 chứng minh bottleneck nằm ở selection/gating, không phải retrieval.

### Taxonomy và Gold

- Runtime taxonomy: 24 mã.
- Mã có positive sample: 23.
- GRI 308-2: 0 positive ở train/validation/calibration/test; chỉ được xử lý zero-shot và bắt buộc duyệt.
- Expert-review shadow: 2.044 ACCEPT, 434 REJECT, 0 UNCERTAIN.
- Dù không còn UNCERTAIN, reviewer provenance chủ yếu là AI/rule/checklist; vì vậy artifact vẫn là shadow, chưa phải Gold độc lập.

### Chất lượng evidence

Cảnh báo ở `VCS_2025_BCTN_block_002855` không phải lỗi Unicode: evidence GRI 306-4 ghép hai đoạn không liền nhau và bỏ phần nội dung ở giữa. Vì yêu cầu evidence phải là nguyên văn liên tục, hệ thống giữ cảnh báo là đúng; không nới substring matcher để tránh hợp thức hóa evidence ghép.

## Kiểm tra kỹ thuật

- `pytest`: 39 passed.
- `compileall`: pass.
- `pip check`: không có broken requirements.
- Streamlit AppTest: 0 exception, một uploader, đúng hai title, không warning trong app.
- Taxonomy strict audit: pass với một warning hợp lệ cho GRI 308-2 zero-shot.

## Việc chưa nên làm

- Không thay `samples.jsonl.gz` production bằng corpus expert-adjudicated shadow hiện tại.
- Không gọi điểm vận hành là calibrated probability hoặc accuracy của từng dòng.
- Không hạ ngưỡng phục hồi đa nhãn chỉ dựa trên smoke sample nhỏ; việc đó dễ tăng false positive.
- Không tạo positive giả cho GRI 308-2 để làm đẹp coverage.

## Khuyến nghị ưu tiên tiếp theo

1. Chuyên gia GRI độc lập ký duyệt một bộ Gold khóa phiên bản, ưu tiên toàn bộ 434 REJECT và một mẫu phân tầng trong 2.044 ACCEPT.
2. Bổ sung positive thật cho GRI 308-2; trước đó giữ zero-shot + review bắt buộc.
3. Tạo evaluation set multi-label đủ lớn, đặc biệt các cặp dễ nhầm: 302-1/302-4, 303-1/303-2/303-5, 306-2/306-4/306-5, 305-1/305-2/305-5.
4. Tối ưu decision layer theo từng mã trên validation, chỉ promote khi tăng recall nhưng không vượt ngân sách false positive đã định trước.
5. Đo calibration sau khi có Gold người duyệt: reliability diagram, ECE/Brier theo nhãn và coverage-risk cho ba mức ưu tiên duyệt.

## Artifact đầu ra

- `reports/baseline_report_after_improvements_2026-11-25.json`
- `reports/llm_smoke_report_after_improvements_2026-11-25.json`
- `data/qa/GOLD_AUDIT_EXPERT_REVIEW.manifest.json`
- `data/processed/samples_expert_adjudicated.jsonl.gz`
