# Báo cáo triển khai và kiểm định senior AI/ML/LLM+RAG

Ngày kiểm định: 2026-11-25  
Phạm vi: corpus phát triển 110 workbook; tuyệt đối không dùng ba file `test_file` để train, tune, calibrate hoặc chọn prompt/ngưỡng.

## 1. Kết luận điều hành

Hệ thống đã qua kiểm tra kỹ thuật và không hồi quy so với baseline. Retrieval/candidate generation đã tương đối tốt,
nhưng tầng quyết định nhãn disclosure và chất lượng gold data vẫn là nút thắt. Release gate hiện cho kết quả:

- `non_regression_pass = true`
- `readiness_pass = false`

Vì vậy dự án phù hợp để trình bày đồ án có human review, chưa phù hợp để tuyên bố tự động hóa hoàn toàn hoặc coi điểm
vận hành là xác suất đúng.

## 2. Các cải tiến đã triển khai

### 2.1. Chống rò rỉ ba file giao diện

- Tạo `data/processed/external_holdout_manifest.json` làm denylist cho `DPM_2024_BCTN`, `TLG_2021_BCTN`,
  `VGT_2023_BCTN`.
- Dataset builder kiểm tra đường dẫn trước khi mở file và kiểm tra `document_id` sau khi dựng record.
- Split writer và evaluator fail-closed nếu record thuộc denylist.
- Luồng inference giao diện vẫn được phép nhận file upload; kết quả upload không đi ngược vào corpus/model.

### 2.2. Chuẩn hóa gold label

- Bổ sung `kb/GOLD_LABEL_POLICY.md` với bốn mức `NONE`, `ENV`, `STANDARD`, `DISCLOSURE`.
- Evidence phải là chuỗi liên tiếp trong target; không chấp nhận evidence suy diễn hoặc ghép rời rạc.
- Kế hoạch/mục tiêu tương lai không được coi là kết quả đã thực hiện.
- `UNCERTAIN` tiếp tục ở shadow, không tự động promote vào training.

### 2.3. Hậu kiểm theo mã GRI

- GRI 302-4: yêu cầu kết quả giảm năng lượng có tỷ lệ hoặc đơn vị năng lượng và không chỉ là kế hoạch tương lai.
- GRI 305-5: yêu cầu giảm phát thải đã xảy ra, không chấp nhận mục tiêu tương lai.
- GRI 304-2: yêu cầu tác động hoặc hành động đa dạng sinh học cụ thể đã thực hiện.
- Loại ngữ cảnh xã hội như “môi trường làm việc/lao động” khi không có tín hiệu môi trường tự nhiên.

### 2.4. Candidate-wise verification

- Trong cùng một lần gọi LLM, mô hình phải đánh giá độc lập từng candidate: supported, evidence và reason.
- Chỉ phục hồi candidate bị bỏ sót khi deterministic disclosure gate, evidence nguyên văn và topic support cùng đồng ý.
- Tối đa phục hồi hai mã; luôn gắn cờ review.
- Mâu thuẫn giữa nhãn cuối và assessment `supported=false` bị ghi issue.
- Output đa nhãn và nhãn có dưới 10 mẫu dương luôn bắt buộc duyệt.

### 2.5. Đánh giá ổn định và release gate

- Bổ sung GroupKFold theo công ty để đo độ ổn định giữa các nhóm doanh nghiệp.
- Bổ sung release gate tách `non-regression` khỏi `absolute readiness`.
- Không thay ngưỡng trong lúc đọc kết quả test; threshold vẫn khóa từ validation/baseline report.

## 3. Kiểm tra dữ liệu và chống leakage

Các artifact phát triển đều vượt qua denylist guard:

| Tập | Số record | Số tài liệu | Số công ty |
|---|---:|---:|---:|
| Toàn bộ samples | 140.029 | 109 | 24 |
| Train | 86.690 | 62 | 14 |
| Validation | 17.929 | 19 | 4 |
| Calibration | 13.968 | 9 | 2 |
| Test nội bộ | 21.442 | 19 | 4 |

Corpus có 110 workbook nhưng chỉ 109 tài liệu có block nội dung; `DQC_2024` không có block được gán. Taxonomy runtime có
24 mã, 23 mã có quan sát; GRI 308-2 không có positive support và phải được coi là zero-shot bắt buộc duyệt.

Data-quality audit:

- 140.029 record được rà soát.
- 0 nhãn bất hợp lệ nghiêm trọng.
- 539 target dài hơn 5 câu, là vùng có nguy cơ evidence/context loãng.
- 1 evidence không phải substring liên tiếp của target; không nới matcher để che lỗi này, cần sửa gold source.

## 4. Kết quả định lượng

### 4.1. Baseline trên internal company-held-out test

| Chỉ số | Kết quả | Readiness target | Trạng thái |
|---|---:|---:|---|
| Environment F1 | 0,801 | 0,800 | Đạt |
| Environment recall | 0,863 | 0,850 | Đạt |
| Multi-label micro-F1 | 0,527 | 0,600 | Chưa đạt |
| Exact-match trên disclosure block | 0,462 | 0,500 | Chưa đạt |
| Fused candidate recall | 0,957 | 0,950 | Đạt |

Không có metric nào giảm so với reference vượt tolerance. Tuy nhiên 2/5 ngưỡng readiness chưa đạt nên không được
diễn giải `non_regression_pass` thành “production ready”.

### 4.2. Group K-fold theo công ty, 3 folds

| Chỉ số | Mean | Std | Min–Max |
|---|---:|---:|---:|
| Environment F1 | 0,707 | 0,022 | 0,690–0,738 |
| Environment recall | 0,867 | 0,021 | 0,836–0,884 |
| Multi-label micro-F1 | 0,488 | 0,025 | 0,464–0,523 |
| Macro-F1 supported | 0,284 | 0,012 | — |
| Exact-match disclosure | 0,418 | 0,032 | — |
| Fused candidate recall | 0,956 | 0,009 | 0,947–0,968 |

Candidate recall ổn định, trong khi classification thấp hơn đáng kể. Điều này chứng minh bottleneck chính không còn là
retrieval mà là quyết định cuối, phân biệt các mã gần nhau và độ sạch/cân bằng của gold labels.

### 4.3. Smoke test RAG + Gemma trên internal locked sample

Mẫu nhỏ: 13 block, 9 block qua environment filter, 5 disclosure block.

| Chỉ số | Kết quả |
|---|---:|
| Environment precision / recall / F1 | 1,000 / 0,778 / 0,875 |
| Multi-label micro-precision | 1,000 |
| Multi-label micro-recall | 0,462 |
| Multi-label micro-F1 | 0,632 |
| Exact-match disclosure | 0,200 |
| Candidate chứa đủ nhãn thật | 1,000 |
| Review rate | 0,462 |
| Mean latency/call | 63,8 giây |

Validator mới ưu tiên precision và giảm false positive, nhưng đổi lại recall thấp. Một block tạo JSON sai cú pháp ở cả lần
đầu và retry; pipeline fail-safe bằng fallback và không bị dừng. Đây vẫn là rủi ro structured-output cần theo dõi. Do chỉ
có 5 disclosure block, smoke test chỉ xác nhận luồng hoạt động, không đủ để suy rộng chất lượng toàn corpus.

## 5. Kiểm tra phần mềm và giao diện

- Unit/integration tests: 43 test đạt.
- Python compile: đạt.
- Dependency consistency (`pip check`): đạt.
- Streamlit AppTest: 0 exception, 0 error, uploader render đúng.
- Cảnh báo `missing ScriptRunContext` chỉ xuất hiện khi chạy Streamlit bare test, không phải lỗi app.

## 6. Hạn chế và khuyến nghị ưu tiên

1. **Ưu tiên sửa gold data, không hạ rule để tăng metric giả tạo.** Rà soát trước các mã có F1 bằng 0 hoặc support rất
   thấp; mọi sửa đổi phải qua adjudication và shadow evaluation.
2. **Tập trung cặp mã dễ nhầm.** GRI 302-4/302-1, 303-1/303-2/303-5, 305-1/305-2/305-5 và 306-2/306-4 cần hard
   negative đối sánh được người duyệt chấp thuận.
3. **Không fine-tune hoặc chọn prompt theo ba file giao diện.** Có thể chạy demo nhiều lần vì inference/cache không làm
   model học thêm; tuyệt đối không đưa kết quả demo vào train/calibration/threshold selection.
4. **Ổn định JSON output.** Giữ retry + fallback, ghi structured-output failure rate vào báo cáo; nếu có tài nguyên, dùng
   model hỗ trợ schema tốt hơn hoặc constrained decoding, nhưng phải benchmark cùng internal locked set.
5. **Hiển thị đúng ngữ nghĩa confidence.** Chỉ gọi là “điểm tin cậy vận hành (chưa hiệu chuẩn)”, không gọi là xác suất.
   Không hiển thị raw model confidence/công thức ở giao diện người dùng; giữ chúng trong audit artifact.
6. **Không tự động chấp nhận đa nhãn.** Giữ mandatory review cho đến khi exact-match disclosure vượt 0,50 ổn định qua
   nhiều group folds và gold audit được chuyên gia ký duyệt.

## 7. Trạng thái chốt

Project hiện đạt mức **demo/research prototype có kiểm soát và human-in-the-loop**. Pipeline chạy được, taxonomy được
khóa, leakage guard hoạt động, retrieval tốt và giao diện không lỗi. Chưa nên tuyên bố production-ready do micro-F1 và
exact-match disclosure chưa đạt gate, một số mã hiếm/zero-shot chưa đủ dữ liệu, và structured output của Gemma còn lỗi.

