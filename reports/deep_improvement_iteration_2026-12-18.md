# Vòng xử lý điểm nghẽn lặp lại — ViGRI_RAG — 2026-12-18

## Mục tiêu và giới hạn

Vòng này xử lý các lỗi lặp lại được ghi nhận trong đánh giá: false positive/false negative do threshold, feature biểu diễn văn bản chưa phù hợp tiếng Việt/OCR, LLM bỏ disclosure dù candidate có sẵn, cổng evidence giữ nhiều nhãn pending, và xu hướng chọn cấu hình theo validation rồi suy giảm trên công ty khác. Không thêm dữ liệu và không thay nhãn chuyên gia.

Đây không phải tuyên bố đạt auto-label chất lượng cao. Support nhãn hiếm/zero-shot và phép đo no-review hiện tại không cho phép tuyên bố như vậy.

## Thay đổi kỹ thuật

- Thêm `feature_mode` cho baseline TF-IDF: `word`, `char`, `word_char`; mặc định vẫn là `word_char` để giữ nguyên mô hình chuẩn. Tham số được truyền qua fit/evaluator/cross-validation và có thể khóa trong benchmark runtime.
- Thêm thí nghiệm validation-only cho ba chế độ feature, fit trên train + calibration, chọn threshold trên validation. Test không được nạp vào script lựa chọn.
- Thêm thí nghiệm validation-only cho word-only với quy tắc threshold per-label hiện tại (minimum support và empirical-Bayes shrinkage), để so sánh cùng policy với baseline hiện hành.
- Tăng `KNOWLEDGE_VERSION` để cache cũ không được tái sử dụng khi cấu hình feature của baseline thay đổi.
- Thêm regression test shape/transform cho các feature mode.

## Kết quả ablation feature

Đánh giá ban đầu dùng ngưỡng toàn cục được chọn riêng theo micro-F1 trên validation:

| Feature | Precision | Recall | Micro-F1 | Exact match disclosure | Block dự đoán rỗng |
|---|---:|---:|---:|---:|---:|
| word | 56.7% | 51.6% | 54.1% | 46.9% | 27.4% |
| char | 59.2% | 42.9% | 49.8% | 41.2% | 36.1% |
| word + char (chuẩn hiện hành) | 60.3% | 47.8% | 53.3% | 46.2% | 32.1% |

Character-only không phù hợp: recall giảm 4.9 điểm và exact match giảm 5.0 điểm so với word+char trong cùng phép thử. Word-only nhỉnh hơn một chút theo micro-F1/exact match ở policy threshold toàn cục; vì vậy nó được kiểm tra thêm với policy threshold per-label hiện hành.

## Xác nhận word-only

| Cấu hình | Split | Micro precision | Micro recall | Micro-F1 | Supported macro-F1 | Exact match disclosure |
|---|---|---:|---:|---:|---:|---:|
| C=4, word+char, threshold per-label | Validation | 58.3% | 48.9% | 53.2% | 22.2% | 48.0% |
| C=4, word-only, threshold per-label | Validation | 58.0% | 53.3% | 55.5% | 26.0% | 48.7% |
| C=4, word+char, threshold per-label | Test | 53.3% | 55.6% | 54.4% | 34.9% | 48.8% |
| C=4, word-only, threshold per-label | Test | 49.8% | 54.7% | 52.1% | 32.3% | 48.4% |

Word-only tăng validation micro-F1 2.35 điểm và exact match 0.72 điểm, nhưng giảm test micro-F1 2.31 điểm, precision 3.52 điểm, supported macro-F1 2.37 điểm và exact match 0.46 điểm. Vì vậy **không triển khai word-only**. Cấu hình hoạt động vẫn là C=4 word+char.

Test đã từng được dùng trước đó để xác nhận ứng viên C=1; do đó phép xác nhận word-only là phép kiểm tra bổ sung, không còn là test hoàn toàn nguyên vẹn cho toàn bộ lịch sử lựa chọn mô hình. Giữ các artifact tách biệt và không dùng kết quả này để chỉnh tiếp threshold.

## Các nút thắt chưa được giải quyết

1. Bốn mã không có positive trong corpus và sáu mã không có support validation/test không thể được học/đo như lớp supervised đáng tin cậy.
2. Candidate recall cao không đảm bảo chọn đúng disclosure. Trên cohort 52 block, 11 gold-code instances ở nhánh fused bị LLM bỏ dù mã đã có candidate; 19 instances được giữ pending review. Đây là cohort nhỏ, không phải ước lượng production.
3. Forced-accept pending suggestions trên cohort đó chỉ đạt precision 53.8%, exact match 19.4%. Không tự động nhận các mã pending.
4. Exact substring quote chỉ xác nhận quote tồn tại trong text; không chứng minh semantic entailment. Cổng library/rule vẫn là heuristic và có trade-off giữa loại false positive với giữ đúng mã hiếm.
5. Word-only cải thiện validation nhưng không tổng quát sang test. Đây là dấu hiệu rõ rằng chọn model/threshold từ một validation group có thể overfit. Không có dữ liệu mới nên độ bất định này không thể được triệt tiêu hoàn toàn.
6. Để chuyển từ “review nhiều” sang “không review”, phải hy sinh coverage bằng abstention hoặc chấp nhận nhiều nhãn sai hơn. Kết quả hiện tại không ủng hộ auto-accept toàn bộ.

## Quyết định

- Giữ benchmark C=4 word+char và policy threshold hiện tại.
- Giữ ablation word/char làm công cụ nghiên cứu, nhưng không bật hai mode đó trong cấu hình active.
- Không nới evidence gate và không bỏ review/pending routing: số liệu cho thấy mức false positive no-review vẫn cao.
- Đánh giá tiếp theo nên dùng nested company-group validation trên phần phát triển, chọn đúng một ứng viên, rồi xác nhận cuối. Không tiếp tục lặp lại lựa chọn trên test hiện tại.

## Artifact và kiểm tra

- Validation feature sweep: `reports/validation_feature_mode_experiment_2026-12-18.json`
- Word-only policy validation: `reports/validation_word_feature_policy_2026-12-18.json`
- Word-only test confirmation: `reports/feature_word_test_confirmation_2026-12-18.json`
- Scripts: `scripts/evaluate_validation_feature_modes.py`, `scripts/evaluate_word_feature_per_label_policy.py`
- Kiểm tra hồi quy: **60 passed**; các module/script đã biên dịch bằng `py_compile`; `git diff --check` không phát hiện whitespace lỗi (chỉ cảnh báo line-ending hiện có).
