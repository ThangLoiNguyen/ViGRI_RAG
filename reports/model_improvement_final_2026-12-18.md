# Kết quả cải thiện mô hình ViGRI_RAG — 2026-12-18

## Tóm tắt quyết định

Đã kiểm tra một số mức regularization cho Logistic Regression trên validation, rồi xác nhận cấu hình được chọn trên test giữ riêng. Kết quả không ủng hộ việc thay cấu hình sản xuất hiện tại `C=4` bằng `C=1`: C=1 làm giảm micro-F1 và exact match disclosure trên test. Do đó cấu hình C=4 và ngưỡng/policy trong benchmark `official-2026-12-16-v2` được giữ nguyên.

Đã sửa lỗi lựa chọn benchmark runtime: hệ thống trước đây có thể lấy `baseline_report.json` hoặc `optimization_eval.json` thuộc release cũ. Hiện policy chỉ được đọc từ báo cáo khớp release và hash corpus đang hoạt động. Kết quả C=1 được giữ riêng dưới tên `logreg_c1_test_confirmation_2026-12-18.json`, không thể bị runtime nhầm là policy chuẩn.

Không đặt hệ thống ở chế độ “auto-accept mọi nhãn và đảm bảo chính xác”. Thí nghiệm forced-accept hiện có cho thấy precision chỉ 53.8% và exact match 19.4%; bỏ review trong điều kiện đó sẽ biến lỗi chưa giải quyết thành nhãn sai đã chốt. Không có bằng chứng thực nghiệm để khẳng định đạt chất lượng không cần review với corpus cố định hiện tại.

## Phạm vi và cách đánh giá

- Release: `official-2026-12-16-v2`; taxonomy 32 mã; không thêm dữ liệu.
- So sánh C ∈ {0.25, 1, 4, 16}. Huấn luyện dùng train + calibration; validation dùng để chọn ngưỡng/chính sách. Test không được nạp vào vòng lựa chọn.
- Chỉ sau khi chọn ứng viên C=1 từ validation mới chạy một lần xác nhận test. Các báo cáo giữ riêng để không ghi đè benchmark chính.
- Chỉ số multilabel được tính trên các block có nhãn disclosure; `exact_match_disclosure` là tỷ lệ block có toàn bộ tập mã đúng.

## Kết quả

| Mô hình / policy | Validation micro-F1 | Test micro-F1 | Test precision | Test recall | Test exact match |
|---|---:|---:|---:|---:|---:|
| C=4, benchmark v2 hiện hành | 0.5318 | **0.5445** | **0.5335** | 0.5560 | **0.4885** |
| C=1, xác nhận trên test | 0.5434 | 0.5287 | 0.4952 | **0.5670** | 0.4608 |

C=1 đạt validation micro-F1 cao hơn khoảng 1.16 điểm phần trăm. Tuy vậy, trên test nó giảm micro-F1 khoảng 1.58 điểm, precision 3.83 điểm và exact match 2.77 điểm; recall tăng 1.10 điểm. Với mục tiêu gán nhãn chính xác, trade-off này không đủ cơ sở để thay C=4.

Ở benchmark C=4, environmental filter trên test có F1 0.7965. Candidate fusion đạt label recall 0.9743 (97.4%) nhưng đây là khả năng đưa mã đúng vào tập ứng viên, không phải độ chính xác cuối của nhãn. Retrieval đang giúp cứu một phần nhãn logistic bỏ sót; nó không tự xác nhận nhãn đúng.

Policy ngưỡng toàn cục trên validation cũng được khảo sát. Với C=4, ép precision đạt ít nhất 90% chỉ đạt precision 94.7% khi recall còn 4.9%, exact match 5.8%, và 93.5% disclosure block bị dự đoán rỗng. Đây là mức abstain gần như toàn bộ, không phải policy hữu dụng để tự động gán đầy đủ.

## Các thay đổi đã thực hiện

1. **Chặn nạp nhầm báo cáo cũ:** `active_baseline_report_path()` chọn benchmark có `release_id`, `samples_sha256`, taxonomy hash và canonical-library hash khớp corpus hiện tại; nếu không có báo cáo hợp lệ thì dùng fallback an toàn thay vì tự lấy một artifact lịch sử. `_saved_retrieval_policy()` chỉ đọc báo cáo đang hoạt động.
2. **Đồng bộ cấu hình baseline lúc inference:** thêm `logreg_c` vào factory/model fit; `label_excel` lấy estimator, C, hierarchy và hard-negative setting từ benchmark đang hoạt động. Giá trị mặc định vẫn là C=4, tương thích báo cáo v2 hiện tại.
3. **Thí nghiệm tái lập được:** thêm `scripts/evaluate_validation_decision_policies.py` để so sánh regularization và policy ngưỡng trên validation; thêm CLI `--logreg-c` vào evaluator để xác nhận ứng viên mà không ghi đè benchmark chính.
4. **An toàn cache:** tăng `KNOWLEDGE_VERSION` để cache mô hình cũ không được dùng lại sau khi thay đổi chính sách/model.
5. **Hồi quy cho chọn benchmark:** thêm kiểm tra trường hợp báo cáo khác release/hash không được chọn.

## Kết luận vận hành

- Tiếp tục dùng benchmark C=4 cho release đang hoạt động.
- Giữ retriever làm thành phần tăng recall ứng viên, không diễn giải candidate recall là final label accuracy.
- Không tắt review gate / không ép ACCEPT cho mọi block dựa trên kết quả hiện có. Thí nghiệm trước đó trên cohort 36 disclosure có forced-accept precision 53.8%, exact match 19.4%; mức này không đáp ứng yêu cầu “không cần review”.
- Với dữ liệu không thể bổ sung, cải thiện tiếp theo nên ưu tiên giảm false positive theo mã bằng threshold/calibration riêng từng mã và đánh giá trên nhiều company-grouped folds; chỉ phát hành thay đổi khi cải thiện ổn định trên các nhóm chưa thấy. Báo cáo hiện tại chưa chứng minh một thay đổi như vậy tốt hơn C=4.

## Artifacts

- Benchmark được giữ làm chuẩn: `reports/baseline_report_2026-12-16_v2.json`
- Thí nghiệm validation: `reports/validation_decision_policy_experiment_2026-12-18.json`
- Xác nhận ứng viên C=1: `reports/logreg_c1_test_confirmation_2026-12-18.json`
- Script thí nghiệm: `scripts/evaluate_validation_decision_policies.py`
