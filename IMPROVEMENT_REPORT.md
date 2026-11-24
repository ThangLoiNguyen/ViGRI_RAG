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
- Thư viện người dùng bổ sung thông tin cho 24/32 mã; 8 mã còn lại giữ taxonomy JSON hiện có.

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
| Candidate label recall@7 | 0,9588 |
| Candidate chứa đủ mọi gold label | 0,9502 |

Kết quả baseline trên ba file giao diện có nhãn gốc:

| File | Env P/R/F1 | Label micro-F1 | Cần duyệt |
|---|---|---:|---:|
| DPM_2024 | 0,5633 / 0,9713 / 0,7131 | 0,7407 | 275/312 |
| TLG_2021 | 0,8163 / 0,8889 / 0,8511 | 0,6341 | 36/65 |
| VGT_2023 | 0,7037 / 0,9268 / 0,8000 | 0,7429 | 40/57 |

## Lỗi và rủi ro đã xác định

1. **Confidence bị hiểu sai.** Giá trị trước đây là số LLM tự khai báo hoặc output LR chưa calibrate, không phải
   xác suất đúng. Báo cáo cũ có 0,95–1 trong khi test micro-F1 chỉ 0,5215.
2. **9/32 mã không có positive sample:** GRI 302-2, 302-5, 304-1, 304-3, 304-4, 305-4, 305-6, 305-7,
   308-2. Các mã này chỉ có thể zero-shot; không thể đánh giá supervised từ bộ hiện tại.
3. **Mất metadata chất lượng.** Bộ workbook mới không có `note`, `confidence_per_label`, `needs_review`;
   toàn bộ 140.029 record đang có confidence rỗng và `needs_review=false`. Sample weighting vì thế dùng fallback.
4. **DPM false positive cao.** Recall 0,9713 nhưng precision 0,5633; các cụm “môi trường kinh doanh/làm việc” và
   nội dung ESG/xã hội chung dễ lọt qua filter.
5. **Nhãn hiếm yếu.** Nhiều mã có F1 bằng 0 hoặc support rất nhỏ; macro-F1 0,3631 thấp hơn nhiều micro-F1.
6. **Chất lượng block:** 539 paragraph dài hơn 5 câu; một evidence không nằm trong target tại
   `VCS_2025_BCTN_block_002855` (GRI 306-4).
7. **LLM có lỗi JSON/latency:** 1/6 call đầu trả JSON lỗi và phải retry; thời gian call đó 187,2 giây,
   trung bình toàn smoke test 80,8 giây/call. Retry giúp không crash nhưng UX còn chậm và khó dự báo.

## Thay đổi đã áp dụng

- Đồng bộ 24 mã từ `Thu_vien_nhan_GRI_ViGRI_RAG.xlsx` vào taxonomy mà vẫn giữ cue/yêu cầu chi tiết sẵn có.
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
3. **Bổ sung positive có chủ đích** cho 9 mã zero-shot và các nhãn support thấp; nếu không tìm được positive,
   thu hẹp taxonomy công bố thay vì tuyên bố mô hình hỗ trợ đủ 32 mã.
4. **Huấn luyện hard negative** cho “môi trường kinh doanh/làm việc”, ESG xã hội, chi phí nguyên liệu/năng lượng,
   nội dung mục lục và mảnh bảng. DPM là nguồn error-analysis ưu tiên.
5. **Classifier phân cấp:** environment → standard 301–308 → disclosure trong nhánh; dùng threshold riêng từng
   nhãn và class-weight/focal loss. Đây là bước có khả năng tăng macro-F1 hơn việc mở rộng retriever.
6. **Giữ candidate retriever hiện tại** vì recall@7 ≈ 0,959; tập trung reranker/cross-encoder và quyết định cuối.
7. **Khôi phục provenance chất lượng** (`annotator`, `needs_review`, confidence/consensus) trong workbook nguồn;
   không mặc định mọi nhãn là sạch.

## Xác minh kỹ thuật

- `pytest -q`: 21 passed.
- Taxonomy audit strict: chạy thành công, không có mã ngoài taxonomy; cảnh báo 9 mã zero-positive.
- Streamlit AppTest: render không exception; có uploader/toggle và cảnh báo Ollama đúng trạng thái.
- HTTP health của Streamlit: 200 `ok` tại port kiểm thử 8511.
- Smoke Gemma trên 7 mẫu company-held-out (6 LLM call): environment F1 1,0; multi-label micro-F1 0,667;
  exact match 0,286; review rate 0,571. Mẫu quá nhỏ, chỉ có giá trị chẩn đoán.
- Báo cáo máy đọc: `reports/baseline_report.json`, `reports/taxonomy_audit.json`,
  `reports/test_file_baseline_report.json`.
