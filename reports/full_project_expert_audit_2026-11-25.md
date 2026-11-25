# Báo cáo rà soát toàn bộ dự án ViGRI_RAG

Ngày audit: 2026-11-25  
Vai trò đánh giá: ML/LLM/RAG system audit  
Kết luận ngắn: **Dự án chạy được end-to-end và có kiến trúc guardrail tốt cho prototype nghiên cứu, nhưng chưa đủ tin cậy để vận hành tự động không có người duyệt.**

## Phạm vi đã chạy

| Hạng mục | Kết quả |
|---|---|
| Unit/integration tests | 37/37 pass |
| `compileall` | Pass |
| `pip check` | Không có dependency lỗi |
| Taxonomy strict | 24 mã runtime; không có mã lạ |
| Data leakage | Không overlap company/document giữa 4 split |
| Raw/smoke isolation | 110 workbook raw và 3 workbook smoke, không trùng file |
| Baseline evaluation | Chạy lại thành công, kết quả deterministic |
| CLI Excel no-LLM | Chạy thành công, tạo đủ 2 workbook |
| Streamlit HTTP | Root và health endpoint HTTP 200 |
| Streamlit AppTest | Render thành công, 0 exception, có file uploader |
| Ollama | v0.35.1; `gemma4:e2b` và các model cần thiết sẵn sàng |
| Full RAG + LLM smoke | Chạy thành công 13 mẫu, 9 LLM calls |
| Gold Audit | Bản expert review có 0 UNCERTAIN |

## Kết quả định lượng

### Baseline trên test company-held-out

- ENV precision 0,7466; recall 0,8633; F1 0,8007; F2 0,8371.
- Disclosure micro-F1 0,5275; macro-F1 0,3734.
- Exact match trên disclosure blocks 0,4621.
- Candidate fused label recall 0,9569.
- Các mã có F1 bằng 0 trên test: GRI 301-3, 303-4, 306-3, 306-5.
- GRI 308-2 không có positive trong train, validation hoặc test; chỉ có thể zero-shot.

### Full RAG + `gemma4:e2b` smoke

- 13 mẫu, trong đó 5 block có disclosure, 4 ENV và 4 negative.
- ENV F1 0,875.
- Multilabel micro-precision 0,875; recall 0,5385; F1 0,6667.
- Exact match tổng 0,6923, nhưng exact match riêng 5 disclosure blocks chỉ **1/5 = 0,20**.
- Candidate chứa 100% nhãn đúng của 5 disclosure blocks; lỗi mất nhãn xảy ra ở LLM/hậu kiểm, không phải retrieval.
- Review rate 46,2%.
- 448,3 giây cho 9 LLM calls; trung bình 49,8 giây/call, dao động khoảng 39–97 giây.

Kích thước smoke quá nhỏ để dùng như benchmark chính thức. Exact match tổng bị nâng bởi các negative dễ; cần luôn báo riêng metric trên disclosure blocks.

## Điểm mạnh

1. Split theo công ty, có calibration split riêng và không phát hiện leakage.
2. Runtime taxonomy khóa đúng 24 mã; mã ngoài profile không được predict.
3. Retrieval tốt: fused candidate recall gần 0,96 trên test và 1,00 trong smoke disclosure.
4. Hậu kiểm precision-first, kiểm tra evidence/candidate/requirement, cap confidence dưới 0,90 và đánh dấu `needs_review`.
5. Output giữ nguyên workbook nguồn, có file chi tiết và provenance.
6. Pipeline deterministic trên artifact hiện tại; baseline rerun khớp report.
7. Cache giúp thời gian CLI giảm từ khoảng 135 giây lần đầu xuống khoảng 11 giây lần sau.

## Vấn đề ưu tiên

### P0/P1 — Chất lượng gold và benchmark

- Gold hiện chưa có chữ ký chuyên gia độc lập; workbook nguồn không có confidence hoặc `needs_review`.
- 301-2, 303-3 và 305-2 có dấu hiệu benchmark-policy conflict: test gán rộng hơn requirement trong thư viện/runtime.
- `GOLD_AUDIT_QUEUE.csv` là queue nguồn bất biến và vẫn trống; kết quả nằm ở `GOLD_AUDIT_EXPERT_REVIEW.csv`. Thiết kế đúng về provenance nhưng dễ gây hiểu nhầm.
- Corpus có 539 target dài trên 5 câu. Block quá dài làm tăng đa nhãn, nhiễu evidence và prompt 14–16 KB.
- Có một cảnh báo `evidence_not_in_target` tại `VCS_2025_BCTN_block_002855`; nội dung thực tế khớp về ngữ nghĩa nhưng khác Unicode normalization/truncation. Nên NFC-normalize trước kiểm tra substring.

### P1 — Recall disclosure và nhãn hiếm

- Bottleneck chính không còn là retriever mà là LLM + requirement gate/post-processing.
- Full RAG smoke giữ precision cao nhưng recall chỉ 0,5385; bỏ sót nhãn trong block đa nhãn.
- Nhiều mã support quá thấp; threshold chung 0,70 làm các mã hiếm không bao giờ vượt ngưỡng.
- GRI 308-2 không thể đánh giá supervised và phải mandatory review.

### P1 — Confidence/calibration

- Raw confidence từ LLM thường 0,95 dù dự đoán thiếu nhãn.
- `confidence` runtime là điểm vận hành heuristic, không phải xác suất đúng; cap 0,89 là hợp lý nhưng chưa giải quyết calibration.
- Shadow calibration cải thiện disclosure test ECE từ 0,0498 xuống 0,0238, nhưng chỉ fit được 6 mã và chưa được dùng trong quyết định runtime.
- Không nên hiển thị hoặc mô tả bất kỳ score nào là “độ chính xác” nếu chưa có reliability curve theo nhãn.

### P1 — Hiệu năng vận hành

- Khoảng 50 giây mỗi LLM call khiến 100 block cần gần 1,4 giờ theo xử lý tuần tự.
- Lần fit/cache đầu mất hơn 2 phút và gần như không có progress theo phase.
- Filter đưa 261/1.195 block của file DPM smoke vào diện môi trường; 11/12 block đầu cần duyệt và nhiều block chỉ là ESG/phát triển bền vững chung. Workload giả còn cao.

### P2 — MLOps và reproducibility

- Worktree có nhiều file đã sửa và artifact mới chưa commit; chưa có model/data version manifest duy nhất nối hash corpus, split, KB, threshold và report.
- Requirements đã pin version và `pip check` pass, nhưng chưa có CI workflow thể hiện trong repo.
- Report LLM ghi latency nhưng chưa phân biệt rõ cache hit, rule-only và call thật trong summary.

## Khuyến nghị triển khai

### Giai đoạn 1 — Khóa gold policy trước khi tối ưu model

1. Double-review tối thiểu toàn bộ test/validation của 301-2, 303-3, 303-5, 305-2 và các mã F1=0.
2. Mỗi quyết định cần `reviewer`, thời gian, reason code và trạng thái bất đồng/adjudicated.
3. Giữ queue nguồn bất biến; promote bằng một manifest chỉ rõ file review nào là canonical.
4. Sửa Unicode normalization cho evidence và chia lại 539 block dài theo cấu trúc bảng/câu nhưng không làm mất quan hệ hàng–tiêu đề.

### Giai đoạn 2 — Cải thiện model theo error source

1. Giữ retriever hiện tại; chưa cần ưu tiên embedding/LLM lớn hơn vì candidate recall đã cao.
2. Đánh giá ablation: LLM-only, rule-only, LLM+gate, LLM+gate+one-label recovery để đo chính xác gate nào làm mất recall.
3. Thay recovery “tối đa một nhãn” bằng per-label verifier cho tất cả candidate có score cao, đặc biệt block đa nhãn.
4. Huấn luyện hard negative chỉ từ 434 REJECT đã adjudicate; không coi mọi ENV là negative.
5. Với nhãn hiếm: threshold shrinkage theo support, class-balanced loss và mandatory-review; không báo F1 khi support quá nhỏ mà không kèm confidence interval.
6. GRI 308-2: thu thập positive thật. Trước khi có dữ liệu, luôn hiển thị zero-shot và bắt buộc duyệt.

### Giai đoạn 3 — Calibration và UX

1. Giữ tên “Điểm tin cậy vận hành”, thêm tooltip công thức/provenance; không gọi là probability.
2. Chỉ deploy calibrator cho nhãn đạt tiêu chí tối thiểu về support, ECE và non-regression; nhãn khác hiển thị band Low/Medium thay vì số thập phân giả chính xác.
3. Thêm hàng đợi review theo ưu tiên: evidence fail → zero-shot → disagreement → low calibrated confidence → multi-label.
4. Thêm progress và ETA cho các pha fit/cache/LLM; cho phép resume và retry từng block.
5. Prebuild model/knowledge artifact khi phát hành để tránh fit 135 giây trên máy người dùng.

### Giai đoạn 4 — Tiêu chí release

Không promote tự động nếu thiếu một trong các điều kiện sau:

- test set đã double-review và policy-consistent;
- không regression ENV F2 và macro-F1 supported;
- disclosure recall đạt ngưỡng đã thống nhất, không chỉ micro-F1;
- không mã production-critical nào F1=0 khi có support đủ;
- calibration ECE/Brier đạt tiêu chí theo label/support;
- p95 latency và review workload nằm trong ngân sách vận hành;
- artifact manifest và Git commit sạch, có thể tái tạo report.

## Kết luận

Hệ thống phù hợp để **hỗ trợ chuyên gia gán nhãn** và tạo candidate/evidence, chưa phù hợp để tự động công bố nhãn cuối. Giá trị lớn nhất hiện tại là retrieval tốt, guardrail rõ và auditability. Ưu tiên tiếp theo không phải đổi sang LLM lớn hơn ngay, mà là chuẩn hóa gold, giảm block quá dài, đo lỗi từng tầng và phục hồi recall đa nhãn có kiểm soát.

