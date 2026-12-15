# ViGRI Gold Label Policy v1.0

Policy này áp dụng cho 110 workbook phát triển. Ba external interface holdout trong
`data/processed/external_holdout_manifest.json` tuyệt đối không được dùng để xây policy,
train, tune, calibration hoặc benchmark nội bộ.

## Bốn mức quyết định

1. `NONE`: không liên quan môi trường tự nhiên; nội dung kinh doanh, tài chính, xã hội hoặc
   “môi trường làm việc” không tự động là môi trường GRI 301–308.
2. `ENV`: có tín hiệu môi trường nhưng chỉ là cam kết, mục tiêu, định hướng hoặc tuyên bố chung.
3. `STANDARD`: xác định rõ nhánh GRI 301–308 nhưng target chưa đáp ứng yêu cầu tối thiểu của
   một disclosure cụ thể.
4. `DISCLOSURE`: target đáp ứng nội dung tối thiểu của mã cụ thể và có evidence nguyên văn,
   liên tục, nằm trong chính target.

Mức cao nhất quyết định `label_level`. Một block có thể có nhiều disclosure. Nhãn không được
suy diễn chỉ từ tiêu đề, context, candidate, ví dụ few-shot hoặc knowledge card.

## Quy tắc evidence

- Evidence phải là chuỗi con liên tục của `target_text` sau chuẩn hóa Unicode.
- Không ghép hai đoạn cách xa nhau thành một evidence span.
- Context trước/sau chỉ hỗ trợ hiểu nghĩa, không thay thế evidence.
- Thiếu evidence: hạ xuống `STANDARD`, `ENV` hoặc `NONE`; không giữ disclosure bằng confidence.

## Quy tắc thời gian và kết quả

- `mục tiêu`, `kế hoạch`, `dự kiến`, `hướng tới`, `lộ trình`, `sẽ` không phải kết quả đã đạt.
- Mã yêu cầu kết quả giảm chỉ được nhận khi target thể hiện kết quả thực tế, không phải BAU
  hoặc mục tiêu tương lai.
- Negative disclosure hợp lệ, ví dụ không có vi phạm hoặc tiền phạt bằng 0, vẫn có thể là
  disclosure nếu đúng yêu cầu mã.

## Adjudication

- `ACCEPT`: code và evidence phù hợp policy.
- `REJECT`: sai code hoặc không đủ mức disclosure; code bị loại được lưu làm hard negative.
- `UNCERTAIN`: chưa đủ căn cứ; không tự động biến thành positive/negative chắc chắn.
- Mọi quyết định phải có reviewer và note. Review AI-assisted luôn là shadow cho tới khi có
  phê duyệt độc lập và vượt non-regression gate.
