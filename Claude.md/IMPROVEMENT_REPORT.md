# Báo cáo audit và đề xuất cải thiện ViGRI-RAG — 24/11/2026

> **Ảnh chụp lịch sử:** báo cáo này phản ánh taxonomy 24 mã và trạng thái dự án ngày 24/11/2026.
> Quy trình hiện hành dùng workbook chuẩn 32 mã và dữ liệu chuyên gia trong `data/raw`; xem
> [`reports/project_results_2026-12-16.md`](../reports/project_results_2026-12-16.md) cho kết quả mới.

## Kết luận điều hành

Bộ dữ liệu mới đã được thay đầy đủ: 110 workbook trong corpus và 3 workbook ngoài corpus để kiểm thử app.
Pipeline chạy được, nhưng chất lượng classifier hiện chỉ ở mức trung bình và chưa cho phép diễn giải confidence
0,95–1 như xác suất đúng. Candidate retrieval tốt; lỗi chính nằm ở lọc môi trường, quyết định nhãn cuối, dữ liệu
Model confidence remains uncalibrated; current Platt calibration uses the dedicated calibration split in shadow mode.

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
| Candidate chứa đủ mọi reference label | 0,9479 |

Kết quả baseline trên ba file giao diện có nhãn gốc:

| File | Env P/R/F1 | Label micro-F1 | Cần duyệt |
|---|---|---:|---:|
| DPM_2024 | 0,7353 / 0,8621 / 0,7937 | 0,7547 | 271/308 |
| TLG_2021 | 1,0000 / 0,7556 / 0,8608 | 0,6667 | 35/59 |
| VGT_2023 | 0,8222 / 0,9024 / 0,8605 | 0,7429 | 38/56 |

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
- UI chỉ hiển thị điểm tin cậy vận hành; đã ẩn `raw_confidence` và cách tính để tránh
  người dùng hiểu nhầm. Hai trường audit vẫn được giữ trong file chi tiết, không dùng làm xác suất đúng.
- Thêm deterministic guard cho semantic heading và OCR fragment: numeric-only block bị loại; heading môi trường/
  phát triển bền vững chỉ được giữ ở mức ENV; heading xã hội/quản trị không được gửi LLM.
- Evidence gate bắt buộc trích dẫn phải nằm trong target và có tín hiệu đúng nhánh/cue. Evidence từ few-shot example
  không còn được fallback thành chính target; nhãn không có bằng chứng bị loại hoặc hạ xuống STANDARD/ENV/NONE.
- Prompt nhắc lại hai lần rằng context, candidate và example không phải evidence của target.
- Khi LLM trả level mâu thuẫn (ví dụ `ENV` nhưng target có cue disclosure), hệ thống chỉ phục hồi disclosure nếu
  baseline đạt ngưỡng 0,70, mã nằm trong candidate và có cue nguyên văn; kết quả phục hồi luôn bắt buộc duyệt.
- Audit guard trên 140.029 block: 7.061 block được xử lý quyết định, không block nào có reference disclosure bị chặn;
  chỉ còn một bất đồng ENV/NONE ở một heading `Môi trường` trong silver label.
- Thêm cổng yêu cầu riêng cho 24 disclosure. Ví dụ: GRI 301-1 phải có khối lượng/thể tích;
  GRI 305-1/2/3 phải có phạm vi/nguồn phát thải; GRI 303-5 phải có lượng/tỷ lệ nước;
  GRI 308 phải nêu rõ tiêu chí hoặc tác động môi trường của nhà cung cấp.
- Thêm B0 guard cho giá/chi phí nguyên liệu, năng suất, tồn kho và đứt gãy chuỗi cung ứng
  không có bằng chứng môi trường; đồng thời giữ các dòng đo ngắn như `Nước (m3)` và `Dầu DO (lít)`.
- Giao diện mặc định `max_blocks=0` (chạy tất cả); nếu người dùng giới hạn, app hiển thị cảnh báo
  rằng kết quả chưa đầy đủ và không được dùng để đánh giá recall.

Replay trên TLG 2021: tầng lọc tăng từ P/R/F1 `0,6563/0,9333/0,7706` lên
`0,7627/1,0000/0,8654`. Replay cổng disclosure trên 50 output LLM cũ tăng micro-precision
từ `0,3514` lên `0,6667` và micro-F1 từ `0,4727` lên `0,6667`; đây là replay hậu kiểm,
không phải benchmark LLM mới toàn bộ 59 block.

Hậu kiểm bổ sung ngày 24/11/2026:

- Giao diện đổi tên điểm thành **Mức tin cậy sau hậu kiểm (không phải xác suất)** và bổ sung
  **Ưu tiên duyệt: Cao/Trung bình/Thấp**. Zero-shot, mọi cảnh báo hoặc điểm dưới 0,60 luôn ở mức Cao.
- Cho phép phục hồi tối đa một disclosure bị LLM bỏ sót khi baseline đạt ít nhất 0,85, thuộc một nhánh chưa được chọn,
  có evidence nguyên văn và vượt cổng yêu cầu riêng của mã. Mọi trường hợp phục hồi đều bắt buộc duyệt và có audit trace.
- Lý do cuối cùng nay ghi cả kết luận hậu kiểm, tránh tình trạng lý do của LLM mâu thuẫn với nhãn sau rule.
- Replay đầy đủ 59 block môi trường của TLG đạt disclosure precision/recall/micro-F1 `0,7600/0,7600/0,7600`;
  environment P/R/F1 `1,0000/0,8222/0,9024`. Đây vẫn chỉ là một tài liệu, chưa phải ước lượng tổng quát.

## Ưu tiên cải thiện

1. **Train directly from the expert-confirmed corpus:** build company-grouped train, calibration, validation, and test splits from `data/raw`; do not create an alternate adjudicated training corpus.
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

- `pytest -q`: 31 passed.
- Taxonomy audit strict: 24 mã runtime, 23 mã supervised, chỉ `GRI 308-2` zero-positive.
- Production knowledge: 948 cards, đúng 24 card-code; kiểm tra không có card/candidate ngoài profile.
- Streamlit AppTest: render không exception; `Số block môi trường tối đa` mặc định bằng 0.
- HTTP health của Streamlit: 200 `ok` tại port kiểm thử 8511.
- Smoke taxonomy mới trên 2 mẫu company-held-out (1 ENV call, 1 negative): environment F1 1,0,
  không có disclosure để tính multi-label. Response là cache hit đúng prompt hash; chỉ xác nhận luồng không lỗi.
- Báo cáo máy đọc: `reports/baseline_report.json`, `reports/taxonomy_audit.json`,
  `reports/test_file_baseline_report.json`.
