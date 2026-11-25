# Báo cáo triển khai cải tiến Senior LLM+RAG — 24/11/2026

## Kết quả đã đưa vào production

- Split theo công ty gồm train / validation / calibration / test, không có company overlap.
- Model/KB của app chỉ dùng train; calibration không tham gia học classifier, validation không fit calibration,
  test không chọn threshold.
- Platt scaling cross-fitted cho environment và các disclosure đủ support; hiện chạy shadow, chưa đổi quyết định nhãn.
- Threshold riêng từng nhãn được co về threshold global theo support và giới hạn ±0,20 để giảm overfit.
- Context trước/sau được đưa vào prompt với cảnh báo không được dùng làm evidence; evidence cuối vẫn phải nằm trong target.
- Queue kiểm duyệt 2.478 lượt nhãn được xuất mà không tự sửa gold.
- App đọc threshold đã khóa từ `reports/baseline_report.json`; cache tự invalid khi train/calibration/taxonomy đổi.

## Split mới

| Split | Công ty | Block | Block môi trường | Lượt nhãn |
|---|---:|---:|---:|---:|
| Train base | 14 | 86.690 | 6.680 | 1.443 |
| Validation | 4 | 17.929 | 1.326 | 372 |
| Calibration OOF | 2 | 13.968 | 935 | 129 |
| Test | 4 | 21.442 | 1.997 | 534 |

Calibrator được fit từ dự đoán của model train-base chưa từng học hai công ty calibration. Sau đó classifier production
được refit trên train + calibration (đúng 16 công ty train của benchmark cũ); validation và test vẫn độc lập.
Calibration đủ support cho `GRI 302-1`, `GRI 302-4`, `GRI 303-2`, `GRI 305-1`, `GRI 305-2`, `GRI 306-2`.
Không tuyên bố 17 mã supervised còn lại đã calibration riêng.

## Benchmark production trên company-held-out test

| Chỉ số | Kết quả |
|---|---:|
| Environment precision / recall / F1 | 0,7466 / 0,8633 / 0,8007 |
| Disclosure micro precision / recall / F1 | 0,5161 / 0,5393 / 0,5275 |
| Disclosure macro-F1 supported | 0,3734 |
| Exact match trên disclosure block | 0,4621 |
| Candidate fused recall | 0,9569 |
| Environment ECE raw → shadow calibrated | 0,0244 → 0,0227 |
| Disclosure ECE raw → shadow calibrated | 0,0498 → 0,0238 |

Test company assignment được neo đúng benchmark cũ nên có thể so trực tiếp: environment F1 và candidate recall giữ nguyên;
disclosure micro-F1 tăng từ 0,5215 lên 0,5275, macro-F1 từ 0,3631 lên 0,3734. Exact match giảm nhẹ
từ 0,4645 xuống 0,4621; đây là trade-off còn phải theo dõi, không được che giấu.

## Ablation và quyết định kỹ thuật

Các cấu hình hierarchy, mọi ENV là hard negative và SGD đều bị loại trong ablation vì giảm chất lượng. Các số ablation
thăm dò ban đầu không được dùng làm benchmark cuối vì được chạy trước khi neo lại test assignment. Production dùng
flat positive-only Logistic Regression, threshold shrinkage và calibration shadow.

Mọi block ENV không được tự động coi là hard negative vì audit cho thấy gold policy chưa đồng nhất. Hierarchy và
hard-negative vẫn có trong code dưới dạng ablation có cờ rõ ràng, nhưng mặc định production tắt.

## Gold audit

| Trạng thái tự động | Số lượt nhãn | Ý nghĩa |
|---|---:|---|
| ACCEPT_CANDIDATE | 1.531 | Rule và evidence hiện có không mâu thuẫn |
| REVIEW_RULE_CONFLICT | 925 | Cần người duyệt; không đồng nghĩa nhãn sai |
| REVIEW_EVIDENCE_MISSING | 22 | Thiếu evidence annotation hợp lệ |

Chuyên gia cần điền `adjudication = ACCEPT / REJECT / UNCERTAIN`, `reviewer`, `review_note` trong
`data/qa/GOLD_AUDIT_QUEUE.csv`. Chỉ các quyết định đã duyệt mới nên được dùng để tạo hard negative hoặc giảm trọng số.

## Giới hạn còn lại

1. Calibration split chỉ có hai công ty và 129 lượt nhãn; ECE thấp chưa đủ chứng minh calibration tốt cho mã hiếm.
2. Disclosure micro-F1 vẫn dưới mục tiêu 0,70; chưa được tuyên bố đạt production tự động không cần duyệt.
3. `GRI 308-2` không có positive trong toàn corpus, luôn zero-shot và bắt buộc duyệt.
4. Operational confidence còn kết hợp LLM, baseline, evidence và cảnh báo; nó là risk score, không phải xác suất đúng.
5. Full LLM evaluation trên DPM/VGT chưa đầy đủ; cần chạy `max_blocks=0` trước khi kết luận end-to-end.

## Xác minh

- `pytest -q`: 33 passed.
- Streamlit AppTest: 0 exception.
- Taxonomy strict: 24 mã runtime, 23 supervised, không có mã ngoài profile.
- First build phải fit train-base rồi refit production; cache hit vẫn chỉ vài giây. Cache tự invalid khi split/report đổi.
