# Thử nghiệm tách bảng OCR theo hàng

Phạm vi: ba workbook trong `test_file`; đây là smoke-test, công ty có báo cáo khác trong train. Không sửa train/holdout hay nhãn gốc. Mỗi hàng giữ cặp header–giá trị, chạy baseline-only, rồi hợp nhất mã về block ban đầu để chấm cùng nhãn tham chiếu.

| Cách chạy | P | R | F1 | Exact match | Candidate recall |
|---|---:|---:|---:|---:|---:|
| Baseline block hiện tại | 97.1% | 47.9% | 64.2% | 20/55 (36.4%) | 94.4% |
| Tách hàng rồi hợp nhất mã | 100.0% | 40.8% | 58.0% | 19/55 (34.5%) | 78.9% |

Không dùng kết quả này để chọn ngưỡng hay tuyên bố chất lượng tổng quát. Xem JSON đi kèm để biết coverage mỗi tài liệu và số hàng được tách.

Artifacts thử nghiệm (ignored output): `outputs/experiments/table_row_split_2026-12-16`.
