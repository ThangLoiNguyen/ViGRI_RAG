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
9. Baseline-only hỗ trợ multi-label; threshold validation sau lần huấn luyện lại: environmental 0,4, disclosure 0,65.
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
- Đã chạy lại smoke Gemma sau tối ưu candidate trên 6 block test company-held-out:
  2 disclosure multi-label phủ 7 nhánh, 2 ENV và 2 negative. 4 block qua filter và được
  gọi LLM; trung bình 61,6 giây/call trên GTX 1650 Ti 4 GB. Environmental F1 = 1,0;
  multi-label micro-precision = 0,778, recall = 0,636, micro-F1 = 0,700; exact match = 0,667.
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

## Cập nhật taxonomy và candidate (2026-11-23)

### Nguyên tắc dữ liệu

- Đã đối chiếu 113 workbook nguồn với `data/raw` theo tên file và SHA-256:
  113/113 khớp, không thiếu, không thừa, không khác nội dung.
- Không tạo synthetic sample, không nhân bản oversampling, không tự suy diễn nhãn.
- Dựng lại corpus cho kết quả không đổi: 142.691 block, 11.496 environmental,
  2.924 block có disclosure, 3.986 label occurrence.

### Audit taxonomy có thể tái lập

Thêm `python -m vigri.taxonomy_audit --strict` và artifact
`reports/taxonomy_audit.json`. Audit phân biệt rõ nhãn có trong KB, nhãn có positive
trong corpus và nhãn baseline thực sự học được từ train.

- 32 nhãn trong KB; 24 nhãn quan sát được; không có nhãn ngoài KB.
- 14 nhãn có >=50 occurrence; 6 nhãn có 10-29; 4 nhãn có 1-9; 8 nhãn có 0.
- Tám nhãn zero-shot: `301-3`, `302-2`, `302-5`, `304-3`, `304-4`, `305-6`,
  `306-5`, `307-1`. Chúng vẫn có thẻ chuẩn cho retriever/LLM nhưng không được
  tuyên bố là supervised. Nếu LLM chọn một trong các mã này, pipeline bắt buộc
  gắn `needs_review`.
- GRI 303 được khóa theo profile 2018: `303-1` interaction, `303-2` quản lý
  tác động xả nước, `303-3` water withdrawal, `303-4` water discharge, `303-5`
  water consumption.

### Tối ưu candidate không dùng test

Ngưỡng baseline bổ sung candidate được grid-search trên validation, giảm từ 0,30
xuống 0,05; giữ retriever top-5 và tối đa 7 candidate. Test chỉ chạy sau khi khóa
cấu hình.

| Candidate metric | Trước | Sau | Chênh lệch |
|---|---:|---:|---:|
| Validation label recall@7 | 94,67% | 97,33% | +2,66 điểm % |
| Validation full-label coverage/block | 93,50% | 96,41% | +2,91 điểm % |
| Test label recall@7 | 93,57% | 97,56% | +3,99 điểm % |
| Test full-label coverage/block | 91,83% | 96,87% | +5,04 điểm % |

Số candidate trung bình trên test là 6,43/7. `GRI 303-3` candidate recall test tăng
từ 52,17% lên 69,57%, nhưng vẫn là điểm yếu cần human review và dữ liệu thực.

### Metric bổ sung

`reports/baseline_report.json` nay có Hamming loss, samples-Jaccard, exact match chỉ trên
block thực sự có disclosure và candidate recall theo từng nhãn. Trên test:

- multi-label micro-F1: 0,549; macro-F1 trên nhãn có support: 0,302;
- disclosure-only exact match: 0,474 (tránh con số 0,743 bị làm đẹp bởi block ENV rỗng nhãn);
- Hamming loss: 0,0134; samples-Jaccard: 0,1407;
- environmental recall: 0,880; F1: 0,704.

Lệnh audit bổ sung trong quy trình tái lập:

```powershell
python -m vigri.taxonomy_audit --strict
```

