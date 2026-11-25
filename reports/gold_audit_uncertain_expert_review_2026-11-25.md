# Báo cáo kiểm duyệt chuyên sâu các dòng `UNCERTAIN`

Ngày kiểm duyệt: 2026-11-25  
Phạm vi: `GOLD_AUDIT_AI_REVIEW.csv`  
Policy: chỉ công nhận disclosure khi bằng chứng nằm trong chính `target_text`; ngữ cảnh không được dùng để bù cho bằng chứng còn thiếu.

## Kết quả

- Số occurrence cần kiểm duyệt: **873**.
- Quyết định mới: **439 ACCEPT**, **434 REJECT**, **0 UNCERTAIN**.
- Toàn bộ file sau hợp nhất: **2.044 ACCEPT**, **434 REJECT**.
- Reviewer được ghi là `CODEX_EXPERT_CHECKLIST_V1`, `review_method=disclosure_specific_expert_checklist`.
- `review_confidence` của lượt kiểm duyệt này được cố ý đặt ở mức **MEDIUM**, không giả mạo chữ ký người duyệt độc lập và không lặp lại lỗi overconfidence.
- GRI 308-2 không xuất hiện trong tập supervised cần phân xử; mã này vẫn thuộc taxonomy runtime 24 mã và được xử lý zero-shot/mandatory review theo thiết kế hiện tại.

## Các lỗi nhãn đã phát hiện và loại bỏ

1. **Năm, số hiệu Scope/GRI bị hiểu nhầm là số liệu công bố.** Các số 2023, 2024, Scope 1/2/3 không còn đủ để vượt cổng định lượng.
2. **EPR/tái chế bao bì bị nhầm với GRI 301-3.** Tỷ lệ tái chế không đồng nghĩa tỷ lệ sản phẩm hoặc bao bì thực tế được thu hồi.
3. **Mô tả dùng nguyên liệu tái chế bị nhầm là disclosure 301-2 hoàn chỉnh.** 301-2 cần tỷ lệ hoặc khối lượng đầu vào tái chế; kế hoạch/lộ trình không được ACCEPT.
4. **Kiểm kê, mục tiêu hoặc phần trăm giảm phát thải bị nhầm với tổng phát thải Scope 1/2/3.** Các mã 305-1/2/3 cần đúng Scope và lượng CO2e.
5. **OCR và đơn vị.** Đã xử lý `kwhă`, `m 3`, `CO 2`, `t CO2-eq`, TOE, Ml/megalit và chữ số dưới Unicode; đồng thời ngăn từ `tận dụng` sau bỏ dấu bị hiểu nhầm thành đơn vị `tấn`.
6. **Nước.** Phân biệt nước lấy vào 303-3, nước xả 303-4 và nước tiêu thụ 303-5; tiêu đề hoặc mảnh số không tự đủ bằng chứng.
7. **Chất thải.** Phân biệt lượng phát sinh thực tế với lượng “có thể giảm” trong tương lai; nhận diện bảng CTNH/dầu thải và phương thức thải bỏ.
8. **Đa dạng sinh học.** Cam kết chung bị REJECT; tác động hoặc biện pháp cụ thể như mất sinh cảnh, vùng đệm, bảo vệ động vật, xen/luân canh được xem xét ACCEPT.
9. **Nhà cung cấp.** Câu chỉ nói về “chuỗi cung ứng” không còn bị hiểu là đã sàng lọc nhà cung cấp theo tiêu chí môi trường.

## Shadow evaluation trên split cố định

| Chỉ số test | Baseline | Expert-adjudicated | Chênh lệch |
|---|---:|---:|---:|
| ENV F2 | 0,8371 | 0,8371 | 0,0000 |
| Micro-F1 | 0,5275 | 0,5492 | +0,0217 |
| Macro-F1 | 0,3734 | 0,3851 | +0,0117 |
| Macro-F1 (nhãn có support) | 0,3734 | 0,4035 | +0,0301 |
| Exact match trên disclosure blocks | 0,4621 | 0,4802 | +0,0181 |
| Fused candidate recall | 0,9569 | 0,9554 | -0,0016 |

Các cải thiện F1 lớn nhất: GRI 305-1, 306-4, 302-3, 302-4, 308-1 và 302-1. Các suy giảm lớn nhất: GRI 301-2, 303-3 và 305-2.

## Nhận định chuyên gia

Suy giảm ở 301-2, 303-3 và 305-2 không nên được “sửa” bằng cách nới checklist để chạy theo test score. Thư viện dự án và `disclosure_requirements_met` quy định rõ:

- 301-2 cần tỷ lệ/khối lượng nguyên liệu đầu vào tái chế;
- 303-3 là lượng nước lấy vào/khai thác, trong thư viện yêu cầu phân loại theo nguồn;
- 305-2 cần Scope 2 và lượng phát thải CO2e.

Do đó đây là dấu hiệu **benchmark-policy conflict**: một phần gold/test hiện có thể đang gán theo chủ đề rộng hơn cổng disclosure runtime. Nếu dùng test nhiễu làm chuẩn duy nhất, mô hình sẽ được thưởng khi over-label.

## Quyết định triển khai

- Đã tạo corpus shadow `samples_expert_adjudicated.jsonl.gz` và report `expert_adjudicated_shadow_report.json`.
- **Chưa ghi đè corpus production** và chưa thay đổi split production.
- Chỉ nên promote sau khi rà lại gold test của 301-2, 303-3, 303-5 và 305-2 theo cùng policy; đặc biệt các block chỉ có mô tả chủ đề, tiêu đề hoặc thiếu lượng/đơn vị.
- Khi có vòng kiểm duyệt độc lập, ưu tiên double-review các REJECT thuộc bốn mã trên và giải quyết bất đồng bằng adjudication có chữ ký người phụ trách dữ liệu.

