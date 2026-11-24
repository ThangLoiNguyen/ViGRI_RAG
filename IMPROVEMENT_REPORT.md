# Báo cáo audit và đề xuất cải thiện ViGRI-RAG — 24/11/2026

## Kết luận điều hành

Bộ dữ liệu mới đã được thay đầy đủ: 110 workbook trong corpus và 3 workbook ngoài corpus để kiểm thử app.
Pipeline chạy được, nhưng chất lượng classifier hiện chỉ ở mức trung bình và chưa cho phép diễn giải confidence
0,95–1 như xác suất đúng. Candidate retrieval tốt; lỗi chính nằm ở lọc môi trường, quyết định nhãn cuối, dữ liệu
thiếu positive cho nhiều mã và confidence chưa được calibration trên gold set độc lập.

## Dữ liệu và chống rò rỉ

- Seed chọn file test giao diện: `20261124`.
- `test_file`: `DPM_2024`, `TLG_2021`, `VGT_2023`; không file nào nằm trong `data/raw` hoặc các split.
- Corpus: 140.029 block đã gán từ 109/110 workbook; `DQC_2024` không có block gán nhãn.
- Split company-held-out: train 100.658, validation 17.929, test 21.442 block.
- 10.938 block môi trường; 1.969 block có disclosure; 2.478 lượt nhãn.
- Taxonomy runtime đã khóa đúng 24 mã theo workbook. 32 mã đầy đủ chỉ còn là tài liệu tham khảo,
  không tham gia classifier, retriever, prompt hay hậu kiểm.

Lưu ý: ba file smoke test chỉ document-held-out. Các năm khác của cùng doanh nghiệp vẫn có thể ở corpus,
vì vậy kết quả ba file này không thay thế benchmark company-held-out.

## Kết quả định lượng

Benchmark company-held-out (ngưỡng chỉ chọn trên validation):

| Chỉ số test | Kết quả |
|---|---:|
| Environment precision / recall / F1 | 0,7466 / 0,8633 / 0,8007 |
| Multi-label micro precision / recall / F1 | 0,5205 / 0,5225 / 0,5215 |
| Macro-F1 (23 nhãn có support) | 0,3631 |
| Exact match trên block disclosure | 0,4645 |
| Candidate label recall@7 | 0,9569 |
| Candidate chứa đủ mọi gold label | 0,9479 |

Kết quả baseline trên ba file giao diện có nhãn gốc:

| File | Env P/R/F1 | Label micro-F1 | Cần duyệt |
|---|---|---:|---:|
| DPM_2024 | 0,5633 / 0,9713 / 0,7131 | 0,7407 | 275/312 |
| TLG_2021 | 0,8163 / 0,8889 / 0,8511 | 0,6341 | 36/65 |
| VGT_2023 | 0,7037 / 0,9268 / 0,8000 | 0,7429 | 40/57 |

## Lỗi và rủi ro đã xác định

1. **Confidence bị hiểu sai.** Giá trị trước đây là số LLM tự khai báo hoặc output LR chưa calibrate, không phải
   xác suất đúng. Báo cáo cũ có 0,95–1 trong khi test micro-F1 chỉ 0,5215.
2. **1/24 mã không có positive sample:** `GRI 308-2`. Mã này chỉ có thể zero-shot, luôn bắt buộc human review
   và không được tuyên bố là đã supervised training.
3. **Mất metadata chất lượng.** Bộ workbook mới không có `note`, `confidence_per_label`, `needs_review`;
   toàn bộ 140.029 record đang có confidence rỗng và `needs_review=false`. Sample weighting vì thế dùng fallback.
4. **DPM false positive cao.** Recall 0,9713 nhưng precision 0,5633; các cụm “môi trường kinh doanh/làm việc” và
   nội dung ESG/xã hội chung dễ lọt qua filter.
5. **Nhãn hiếm yếu.** Nhiều mã có F1 bằng 0 hoặc support rất nhỏ; macro-F1 0,3631 thấp hơn nhiều micro-F1.
6. **Chất lượng block:** 539 paragraph dài hơn 5 câu; một evidence không nằm trong target tại
   `VCS_2025_BCTN_block_002855` (GRI 306-4).
7. **LLM từng có lỗi JSON/latency:** smoke trước khi khóa taxonomy ghi nhận 1/6 call phải retry và trung bình
   80,8 giây/call. Đây vẫn là rủi ro vận hành cần theo dõi; báo cáo hiện tại dùng cache theo prompt hash.

## Thay đổi đã áp dụng

- Khóa `gri_env_standards.json` đúng 24 mã runtime; tách 32 mã tham khảo sang `gri_all_standards.json`.
- Classifier, cards, retriever, candidate, prompt, validation và hậu kiểm cùng dùng một label space 24 mã.
- Mã disclosure ngoài profile bị loại và ghi lỗi, không còn bị hạ âm thầm xuống mức nhánh.
- Tune lại threshold trên validation: environment 0,50; disclosure 0,70.
- Không cho các từ mơ hồ `môi trường`, `xanh`, `bền vững` tự override bộ lọc.
- Tách `raw_confidence` và `confidence` vận hành. Điểm vận hành kết hợp LLM/LR, agreement, evidence; cắm trần
  0,89, tối đa 0,59 khi có cảnh báo và 0,49 khi model trả `UNCERTAIN`.
- UI ghi rõ confidence chưa hiệu chuẩn; output chi tiết lưu cả phương pháp tính.

## Ưu tiên cải thiện

1. **Tạo gold calibration set độc lập** tối thiểu 500–1.000 block, lấy mẫu phân tầng theo mã/công ty/năm và có
   hai annotator + adjudication. Không calibration trên test hay trên nhãn do chính model sinh.
2. **Calibrate theo nhiệm vụ:** Platt/isotonic cho environment; per-label hoặc nhóm-label calibration cho
   disclosure. Báo Brier score, ECE, reliability diagram và coverage-risk, không chỉ F1.
3. **Bổ sung positive có chủ đích** cho `GRI 308-2` và các nhãn support thấp; cho đến lúc đó phải hiển thị
   `GRI 308-2 — zero-shot, cần chuyên gia xác nhận`.
4. **Huấn luyện hard negative** cho “môi trường kinh doanh/làm việc”, ESG xã hội, chi phí nguyên liệu/năng lượng,
   nội dung mục lục và mảnh bảng. DPM là nguồn error-analysis ưu tiên.
5. **Classifier phân cấp:** environment → standard 301–308 → disclosure trong nhánh; dùng threshold riêng từng
   nhãn và class-weight/focal loss. Đây là bước có khả năng tăng macro-F1 hơn việc mở rộng retriever.
6. **Giữ candidate retriever hiện tại** vì recall@7 ≈ 0,957; tập trung reranker/cross-encoder và quyết định cuối.
   Việc khóa 24 mã làm recall giảm nhẹ 0,19 điểm phần trăm do IDF/ranking thay đổi, đổi lại loại hoàn toàn
   nguy cơ candidate ngoài phạm vi.
7. **Khôi phục provenance chất lượng** (`annotator`, `needs_review`, confidence/consensus) trong workbook nguồn;
   không mặc định mọi nhãn là sạch.

## Xác minh kỹ thuật

- `pytest -q`: 21 passed.
- Taxonomy audit strict: 24 mã runtime, 23 mã supervised, chỉ `GRI 308-2` zero-positive.
- Production knowledge: 948 cards, đúng 24 card-code; kiểm tra không có card/candidate ngoài profile.
- Streamlit AppTest: render không exception; có uploader/toggle và cảnh báo Ollama đúng trạng thái.
- HTTP health của Streamlit: 200 `ok` tại port kiểm thử 8511.
- Smoke taxonomy mới trên 2 mẫu company-held-out (1 ENV call, 1 negative): environment F1 1,0,
  không có disclosure để tính multi-label. Response là cache hit đúng prompt hash; chỉ xác nhận luồng không lỗi.
- Báo cáo máy đọc: `reports/baseline_report.json`, `reports/taxonomy_audit.json`,
  `reports/test_file_baseline_report.json`.
