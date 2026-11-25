# Review kết quả giao diện DPM 2024 — 25/11/2026

## Phạm vi

- File chạy: `DPM_2024_BCTN.output.xlsx`
- Model: `gemma4:e2b`
- Ngưỡng môi trường: `p_env = 0,50`
- Giới hạn block: `0` — xử lý toàn bộ
- Nhãn tham chiếu đối chiếu: `test_file/DPM_2024_BCTN_gan_nhan_GRI.xlsx`
- Output chi tiết: `outputs/labeled/DPM_2024_BCTN.gri_details.xlsx`

Nhãn trong file test được dùng như reference để tính agreement, nhưng chưa thể coi là Gold tuyệt đối vì có các mâu thuẫn policy được nêu bên dưới.

## Thống kê lượt chạy

| Đại lượng | Số lượng | Tỷ lệ |
|---|---:|---:|
| Block nội dung | 1.195 | 100% |
| Qua bộ lọc môi trường | 261 | 21,8% |
| Được kết luận liên quan môi trường | 170 | 14,2% |
| Bị hạ về NONE sau LLM/hậu kiểm | 91 | 7,6% tổng block |
| DISCLOSURE | 23 | 1,9% tổng block |
| STANDARD | 21 | 1,8% tổng block |
| ENV | 126 | 10,5% tổng block |
| Cần duyệt | 137 | 52,5% số block qua lọc |

Trong 170 block cuối cùng được coi là môi trường, 101 block cần duyệt, tương đương 59,4%. Trong 23 block disclosure, 15 block cần duyệt, tương đương 65,2%.

## Agreement với nhãn tham chiếu

### Bộ lọc môi trường

| Chỉ số | Giá trị |
|---|---:|
| Reference environmental | 174 |
| Predicted environmental | 170 |
| True positive | 141 |
| False positive theo reference | 29 |
| False negative theo reference | 33 |
| Precision | 0,8294 |
| Recall | 0,8103 |
| F1 | 0,8198 |
| Accuracy | 0,9481 |

Kết quả này cho thấy `p_env=0,50` đang hợp lý cho DPM. Không nên tăng lên 0,60 vì recall đã chỉ còn khoảng 81% theo reference.

### Disclosure đa nhãn — tính nghiêm ngặt theo reference hiện có

| Chỉ số | Giá trị |
|---|---:|
| Reference disclosure blocks | 20 |
| Predicted disclosure blocks | 23 |
| Micro-precision | 0,3871 |
| Micro-recall | 0,5217 |
| Micro-F1 | 0,4444 |
| Macro-F1 | 0,2949 |
| Exact-match trên 20 block disclosure | 0,3000 |

`Exact-match all blocks = 0,9791` không có nhiều ý nghĩa vì 1.175/1.195 block không mang disclosure reference; lớp âm quá lớn làm accuracy bị thổi phồng.

## Per-label nghiêm ngặt

| Mã | Support | Pred | TP | FP | FN | F1 |
|---|---:|---:|---:|---:|---:|---:|
| GRI 301-3 | 1 | 1 | 0 | 1 | 1 | 0,000 |
| GRI 302-1 | 1 | 1 | 0 | 1 | 1 | 0,000 |
| GRI 302-4 | 2 | 8 | 2 | 6 | 0 | 0,400 |
| GRI 303-2 | 1 | 1 | 0 | 1 | 1 | 0,000 |
| GRI 304-2 | 3 | 0 | 0 | 0 | 3 | 0,000 |
| GRI 305-1 | 2 | 0 | 0 | 0 | 2 | 0,000 |
| GRI 305-5 | 0 | 5 | 0 | 5 | 0 | 0,000 |
| GRI 306-1 | 1 | 2 | 1 | 1 | 0 | 0,667 |
| GRI 306-2 | 10 | 8 | 7 | 1 | 3 | 0,778 |
| GRI 306-3 | 1 | 1 | 1 | 0 | 0 | 1,000 |
| GRI 307-1 | 1 | 4 | 1 | 3 | 0 | 0,400 |

GRI 306-2 và 306-3 là phần hoạt động tốt nhất. Các nhánh yếu nhất trong lượt chạy là 301, 303, 304 và 305.

## Các lỗi mô hình đáng chú ý

1. `001060`: đúng GRI 302-4 nhưng thêm GRI 305-5; score 0,61 và không bị flag.
2. `001193`: reference GRI 305-1 nhưng model chuyển sang GRI 305-5; nhầm “kiểm kê phát thải” với “kết quả giảm phát thải”.
3. `001222`: reference GRI 303-2 + 306-2, model trả 306-1 + 306-2; bỏ nhánh nước thải và thêm nhánh phát sinh chất thải.
4. `001233`: reference GRI 306-2, model trả GRI 303-2 và Standard GRI 305; gate đã loại đúng mã top baseline.
5. `001258`: reference GRI 306-2 nhưng model chỉ ENV, score 0,79 và không flag.
6. `001037`, `001058`: gán GRI 305-5 cho mục tiêu/kế hoạch tương lai, trong khi disclosure này cần kết quả giảm phát thải đã đạt được.
7. `000695`: gán GRI 302-4 cho định hướng dài hạn, chưa có kết quả giảm năng lượng.

Trong 14 mismatch trên 20 block disclosure reference, 9 mismatch được flag và 5 mismatch không được flag. Review gate vì vậy bắt được 64,3% lỗi disclosure reference nhưng vẫn bỏ lọt các lỗi có score trung bình/cao.

## Những trường hợp reference có khả năng thiếu hoặc không nhất quán

Các dự đoán sau bị tính là false positive theo file reference nhưng có cơ sở chuyên môn tốt:

- `001185`: “không xảy ra sự cố dẫn đến vi phạm pháp luật…” phù hợp GRI 307-1.
- `001228`: bảng khí, dầu, xăng, điện với đơn vị và khối lượng phù hợp GRI 302-1.
- `001286`: “không bị xử phạt vi phạm hành chính về môi trường” phù hợp GRI 307-1.
- `001292`: chuẩn bị thực hiện trách nhiệm tái chế bao bì là biện pháp quản lý chất thải, có thể thuộc GRI 306-2 tùy gold policy.

Ngược lại, một số positive reference quá rộng so với policy hiện tại:

- `001038`: chỉ có câu “Sử dụng năng lượng tái tạo”, chưa đủ số liệu cho GRI 302-1.
- `001030`, `001052`, `001086`: chỉ là định hướng/heading về đa dạng sinh học, chưa mô tả tác động đáng kể theo GRI 304-2.
- `001193`, `001194`: nói đã lập/cung cấp kiểm kê nhưng không có gross emissions/scope/số liệu theo yêu cầu chặt của GRI 305-1.
- `001221`: nói thực hiện EPR nhưng không có tỷ lệ/khối lượng sản phẩm hoặc bao bì thu hồi theo gate hiện tại của GRI 301-3.

Trong 23 label occurrences của reference, 7 occurrences không qua `disclosure_requirements_met` hiện tại. Ngoài ra, reference đánh môi trường cho một số block thuần xã hội/tài chính như lương 3P, cổ đông, thuế, giao dịch bên liên quan và doanh số. Vì vậy precision/recall nghiêm ngặt ở trên là **label agreement**, chưa phải độ chính xác chuyên gia cuối cùng.

## Đánh giá điểm vận hành

| Ưu tiên | Số block | Điểm trung bình | Khoảng điểm |
|---|---:|---:|---:|
| Cao | 137 | 0,521 | 0,34–0,59 |
| Trung bình | 54 | 0,722 | 0,61–0,79 |
| Thấp | 70 | 0,846 | 0,80–0,89 |

Phân tầng điểm hoạt động đúng theo thiết kế, nhưng không phải xác suất đúng. Ví dụ `001194` có 0,89 nhưng chỉ trả Standard GRI 305 thay vì disclosure reference GRI 305-1; `001222` có 0,76 nhưng sai exact multi-label. Không nên dùng ngưỡng điểm đơn lẻ để tự động chấp nhận nhãn.

## Kết luận chuyên gia

- Bộ lọc môi trường đạt mức tốt trên DPM: F1 khoảng 0,82; giữ `p_env=0,50`.
- Decision layer disclosure còn yếu: exact-match 30% trên positive reference và micro-F1 0,444 theo reference nghiêm ngặt.
- Model làm tốt nhất ở quản lý/phát sinh chất thải GRI 306 và các câu tuân thủ rõ ràng GRI 307-1.
- Lỗi lớn nhất là nhầm kế hoạch/biện pháp thành kết quả disclosure, đặc biệt GRI 302-4 và 305-5; đồng thời bỏ sót/giảm cấp GRI 304-2, 305-1 và 301-3.
- Reference DPM cần adjudication lại trước khi dùng làm Gold benchmark; nếu không, mô hình đúng thêm mã vẫn bị tính sai và các nhãn quá rộng lại được tính là đúng.
- Không nên chỉnh mô hình trực tiếp theo DPM vì đây là một trong ba file test giao diện. Các lỗi này nên được chuyển thành policy/test case tổng quát, kiểm chứng trên validation của 110 file trước khi thay đổi production.
