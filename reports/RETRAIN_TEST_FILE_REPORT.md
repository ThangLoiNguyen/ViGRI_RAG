# Báo cáo huấn luyện lại với `test_file`

Ngày chạy: 23/11/2026. Toàn bộ số liệu dưới đây được tạo từ dữ liệu hiện có, không sinh mẫu tổng hợp.

## Phạm vi giữ lại để kiểm thử giao diện

- `CMX_2021_BCTN_gan_nhan_GRI.xlsx`
- `DBC_2022_BCTN_gan_nhan_GRI.xlsx`
- `HPG_2025_BCTN_gan_nhan_GRI.xlsx`

Cả ba `document_id` có 0 lần xuất hiện trong `data/processed/samples.jsonl.gz`. Các năm khác
của CMX, DBC và HPG vẫn được giữ theo yêu cầu “ba file test, phần còn lại training”. Vì vậy đây
là document-held-out, không được diễn giải là company-held-out.

## Corpus và model giao diện mới

- 140.740 block từ 109 báo cáo có block đã gán nhãn trong 110 workbook ở `data/raw`.
- 11.372 block môi trường; 2.883 block có mã disclosure.
- Model giao diện fit lại từ đầu trên toàn bộ 140.740 block còn lại.
- 24 nhãn có dữ liệu dương để học có giám sát; 8 nhãn tiếp tục dùng normative zero-shot.
- 859 knowledge cards.
- Ngưỡng được khóa từ validation: môi trường 0,40; disclosure 0,65.

## Benchmark nội bộ chống rò rỉ theo doanh nghiệp

Benchmark này độc lập với ba file smoke test. Model benchmark chỉ học từ train nội bộ:

- Train: 91.173 block / 74 báo cáo / 16 doanh nghiệp.
- Validation: 14.307 block / 17 báo cáo / 4 doanh nghiệp.
- Test: 35.260 block / 18 báo cáo / 4 doanh nghiệp.
- Giao nhau company giữa train/validation/test: 0.
- Test không tham gia chọn ngưỡng.

Kết quả test nội bộ:

- Bộ lọc môi trường: precision 0,589; recall 0,878; F1 0,705.
- Phân loại multi-label: micro-F1 0,546; supported macro-F1 0,290.
- Fused candidate label recall@7: 0,976.

Các nhãn hiếm vẫn có F1 bằng 0 hoặc support rất thấp; không nên dùng micro-F1 để che khuất hạn
chế này. Báo cáo đầy đủ nằm ở `reports/baseline_report.json`.

## Smoke test luồng giao diện

Chạy baseline-only trên 20 block qua bộ lọc đầu tiên của mỗi file (không gọi LLM):

| File | Tổng block nội dung | Qua bộ lọc môi trường | Block chạy smoke | Cần duyệt trong 20 block |
|---|---:|---:|---:|---:|
| CMX 2021 | 343 | 45 | 20 | 14 |
| DBC 2022 | 420 | 61 | 20 | 13 |
| HPG 2025 | 1.188 | 141 | 20 | 10 |

Cả ba file đều tạo thành công workbook gán nhãn và workbook chi tiết trong
`outputs/test_file_smoke/`. Đây chỉ là kiểm thử kỹ thuật. Quan sát định tính cho thấy baseline còn
false positive, đặc biệt các câu có “công suất/sản lượng” có thể bị nhầm thành GRI 301-1; kết quả
baseline-only không thay thế bước LLM và human review.

## Xác minh

- Taxonomy audit strict: không có nhãn lạ; 8 nhãn không có positive vẫn được báo zero-shot.
- Unit test: 20/20 đạt.
