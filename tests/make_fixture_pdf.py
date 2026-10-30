"""Tạo PDF mẫu (chương/mục/đoạn văn/bảng tiếng Việt) để kiểm thử D1 khi chưa có PDF gốc."""
import sys
from pathlib import Path

import pymupdf

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
CONTENT = [
    ("h1", "BÁO CÁO PHÁT TRIỂN BỀN VỮNG"),
    ("h2", "Quản lý năng lượng"),
    ("p", "Điện mặt trời tiếp tục được sử dụng cho hoạt động sản xuất. Tuy nhiên vì lý do an toàn PCCC, "
          "diện tích mái lắp đặt pin mặt trời đã bị thu hẹp, theo đó, tỷ trọng điện mặt trời sử dụng đạt "
          "7,3% tổng lượng điện tiêu thụ."),
    ("table", [["Chỉ tiêu", "2024", "2025"], ["Điện tiêu thụ (MWh)", "41.200", "43.880"],
               ["Điện mặt trời (%)", "9,2", "7,3"]]),
    ("h2", "Sử dụng nước"),
    ("p", "Tại các cụm nhà máy, An Cường sử dụng nguồn nước cấp do Ban quản lý Khu công nghiệp Đất Cuốc "
          "cung cấp, đáp ứng tiêu chuẩn QCVN 01-1:2018/BYT của Bộ Y tế cũng như hạn mức sử dụng theo quy "
          "định của nhà nước và của Ban quản lý Khu công nghiệp."),
    ("h1", "QUẢN TRỊ DOANH NGHIỆP"),
    ("h2", "Hoạt động của Hội đồng quản trị"),
    ("p", "Trong năm 2025, Hội đồng quản trị đã tổ chức 6 cuộc họp và ban hành 15 nghị quyết. "
          "Công ty thành lập nhóm nghiên cứu để giảm phát thải khí CO2 trực thuộc Ban điều hành."),
]


def main(out):
    doc = pymupdf.open()
    page, y = doc.new_page(), 60
    for kind, val in CONTENT:
        if y > 700:
            page, y = doc.new_page(), 60
        if kind == "table":
            x0, cw, rh = 60, 160, 20
            for r, row in enumerate(val):
                for c, cell in enumerate(row):
                    rect = pymupdf.Rect(x0 + c * cw, y + r * rh, x0 + (c + 1) * cw, y + (r + 1) * rh)
                    page.draw_rect(rect, width=0.7)
                    page.insert_textbox(rect + (3, 3, -3, -3), cell, fontname="dv", fontfile=FONT, fontsize=9)
            y += len(val) * rh + 20
            continue
        size = {"h1": 18, "h2": 13, "p": 10}[kind]
        rect = pymupdf.Rect(60, y, 540, y + 200)
        page.insert_textbox(rect, val, fontname="dv", fontfile=FONT, fontsize=size)
        lines = max(1, int(len(val) * size * 0.5 / 480) + 1)
        y += lines * size * 1.4 + 14
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print("Đã tạo", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/sample_report.pdf")
