# Báo cáo cải tiến ViGRI-RAG

## Phạm vi và giao thức

- Corpus production: 113 workbook V3; 112 workbook có block nội dung, `DQC_2024` không góp record.
- Corpus chuẩn hóa: 142.691 block, 11.496 environmental, 2.924 disclosure block,
  3.986 label occurrence và 11.245 `needs_review`.
- Split theo `company_id`, seed 42: không có doanh nghiệp giao nhau giữa train/validation/test.
- Threshold chỉ được chọn trên validation. Test không tham gia chọn threshold.
- Benchmark trong báo cáo này không gọi Gemma; nó đo filter, supervised baseline và
  candidate-generation. Cần một vòng đánh giá LLM riêng sau human review.

## Cải tiến đã thực hiện

1. Đồng bộ toàn bộ 113 workbook và 7 QA artifact vào repository.
2. Loader chuẩn hóa alias schema có kiểm chứng (`VNM_2025`: `o` -> `document_id`).
3. Parse `confidence_per_label` HIGH/MEDIUM/LOW và giữ nguyên `needs_review`.
4. Tạo train/validation/test company-held-out và manifest tái lập.
5. Logistic Regression dùng sample weight theo confidence; classifier disclosure dùng trọng số
   positive riêng theo nhãn.
6. Few-shot không còn lấy 40 record đầu: ưu tiên confidence, evidence và round-robin
   doanh nghiệp để tăng đa dạng.
7. Hard negative và evidence của ví dụ được đưa thật sự vào prompt.
8. LLM schema yêu cầu evidence nguyên văn theo từng nhãn; evidence không hợp lệ bị
   thay bằng extractive fallback và đánh dấu review, không còn dùng 300 ký tự đầu block.
9. Baseline-only hỗ trợ multi-label; threshold validation: environmental 0,4, disclosure 0,6.
10. Thêm evaluation cho filter, multi-label, per-label và candidate recall.

## Split cố định

| Split | Companies | Documents | Records | Environmental | Disclosure blocks | Label occurrences |
|---|---:|---:|---:|---:|---:|---:|
| Train | 16 | 75 | 91.593 | 6.507 | 1.584 | 2.158 |
| Validation | 4 | 19 | 15.838 | 1.248 | 446 | 600 |
| Test | 4 | 18 | 35.260 | 3.741 | 894 | 1.228 |

Tỷ lệ record không đúng 70/15/15 tuyệt đối do ràng buộc giữ nguyên doanh nghiệp và
phân bố kích thước doanh nghiệp rất lệch. Đây là đánh đổi chấp nhận được: chống leakage
quan trọng hơn làm đẹp tỷ lệ block.

## Kết quả benchmark

| Thành phần | Validation | Test |
|---|---:|---:|
| Environmental precision | 0,534 | 0,587 |
| Environmental recall | 0,888 | 0,880 |
| Environmental F1 | 0,667 | 0,704 |
| Environmental F2 | 0,784 | 0,800 |
| Multi-label micro precision | 0,593 | 0,509 |
| Multi-label micro recall | 0,657 | 0,595 |
| Multi-label micro-F1 | 0,623 | 0,549 |
| Multi-label macro-F1 | 0,334 | 0,289 |
| Retriever label recall@5 | 0,782 | 0,804 |
| Fused candidate label recall@7 | 0,947 | 0,936 |
| Fused candidate bao phủ đủ nhãn/block | 0,935 | 0,918 |

## Nhận định chuyên môn

- Candidate fusion là thành phần mạnh nhất: recall@7 93,6% trên unseen companies, đủ tốt
  để LLM làm reranker/classifier cuối. Khoảng 6,4% label thật không vào candidate vẫn là
  trần trên của pipeline.
- Environmental recall 88,0% có nghĩa khoảng 12% positive có thể bị chặn trước LLM. Với
  use case gán nhãn hỗ trợ con người, nên ưu tiên recall và chấp nhận precision thấp hơn.
- Chênh lệch micro-F1 (0,549) và macro-F1 (0,289) xác nhận long-tail nghiêm trọng. Các
  nhãn 302-3, 303-3/4/5, 305-3/4, 306-3/4 có recall rất thấp hoặc bằng 0.
- `GRI 305-5` có recall khá nhưng precision thấp, cho thấy confusion giữa cam kết giảm phát
  thải và kết quả/biện pháp đã thực hiện.
- Exact match cao bị chi phối bởi 7.732 block ENV không có disclosure, vì vậy không nên
  dùng exact match đơn lẻ để tuyên bố chất lượng.

## Chất lượng dữ liệu và rủi ro còn lại

- 3.514/3.986 label occurrence là MEDIUM, chỉ 472 HIGH; corpus chưa phải expert gold.
- 546 paragraph dài hơn 5 câu; cần kiểm tra chunking trước khi kết luận model.
- 10 evidence không nằm nguyên văn trong target. Chúng bị loại khỏi evidence few-shot,
  nhưng label vẫn được giữ cho supervised baseline.
- Chỉ 24/32 disclosure trong Knowledge Base có positive sample. Tám mã còn lại chỉ có thể
  được xử lý zero-shot qua RAG/LLM và chưa có test support.
- `GRI 307-1` có trong Knowledge Base/rules nhưng không có trong nhãn V3. Cần chủ sở hữu
  taxonomy quyết định giữ GRI 307 hay ánh xạ sang GRI 2-27 trước khi công bố kết quả.
- Đã chạy smoke Gemma trên 6 block test company-held-out: 2 disclosure multi-label phủ 7 nhánh,
  2 ENV và 2 negative. 4 block qua filter và được gọi LLM; trung bình 59,5 giây/call
  trên GTX 1650 Ti 4 GB. Environmental F1 = 1,0; multi-label micro-F1 = 0,444; exact match = 0,667.
  Cỡ mẫu này chỉ có giá trị chẩn đoán, không đủ để công bố hiệu năng. Lỗi quan sát
  chính là candidate thiếu nhãn thật và LLM gán thừa disclosure.

## Artifact và lệnh tái lập

```powershell
python -m vigri.d2_dataset
python -m vigri.d2_split --seed 42 --trials 10000
python -m vigri.evaluate
ollama serve
python -m vigri.evaluate_llm --per-standard 1 --n-env 2 --n-negative 2
pytest -q
```

- `data/processed/data_quality_report.json`
- `data/processed/split_manifest.json`
- `reports/baseline_report.json`
- `reports/llm_smoke_report.json`

