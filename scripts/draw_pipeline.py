from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "pipeline_overview.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

W, H = 1800, 2440
BG = "#F4F7F6"
INK = "#18322B"
MUTED = "#52665F"
GREEN = "#176B55"
PALE_GREEN = "#E4F3EC"
BLUE = "#E8F0FA"
PALE_BLUE = "#2F6190"
GOLD = "#FFF2D8"
GOLD_INK = "#8C6416"
ROSE = "#FBE8E7"
ROSE_INK = "#A64740"
WHITE = "#FFFFFF"
LINE = "#789087"

font_dir = Path("C:/Windows/Fonts")
regular = ImageFont.truetype(str(font_dir / "arial.ttf"), 32)
small = ImageFont.truetype(str(font_dir / "arial.ttf"), 25)
tiny = ImageFont.truetype(str(font_dir / "arial.ttf"), 22)
bold = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 37)
title_font = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 62)
section_font = ImageFont.truetype(str(font_dir / "arialbd.ttf"), 39)

im = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(im)


def centered(text, cx, y, font, fill):
    box = d.textbbox((0, 0), text, font=font)
    d.text((cx - (box[2] - box[0]) / 2, y), text, font=font, fill=fill)


def wrap(text, font, max_width):
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if d.textbbox((0, 0), trial, font=font)[2] <= max_width:
            line = trial
        else:
            if line:
                lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def card(box, heading, body, fill=WHITE, accent=GREEN, heading_size=bold, body_size=small,
         border="#D3DFDA", radius=24):
    x1, y1, x2, y2 = box
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=border, width=3)
    d.rounded_rectangle((x1, y1, x1 + 12, y2), radius=6, fill=accent)
    centered(heading, (x1 + x2) // 2 + 5, y1 + 22, heading_size, INK)
    lines = []
    for paragraph in body.split("\n"):
        lines += wrap(paragraph, body_size, x2 - x1 - 56) or [""]
    line_h = body_size.size + 1
    yy = y1 + 76
    for line in lines:
        centered(line, (x1 + x2) // 2 + 5, yy, body_size, MUTED)
        yy += line_h


def arrow(start, end, color=LINE, width=6, dashed=False):
    x1, y1 = start
    x2, y2 = end
    if dashed:
        import math
        length = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        at = 0
        while at < length - 22:
            stop = min(at + 18, length - 22)
            d.line((x1 + ux * at, y1 + uy * at, x1 + ux * stop, y1 + uy * stop), fill=color, width=width)
            at += 30
    else:
        d.line((x1, y1, x2, y2), fill=color, width=width)
    import math
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 20
    left = (x2 - size * math.cos(angle - .48), y2 - size * math.sin(angle - .48))
    right = (x2 - size * math.cos(angle + .48), y2 - size * math.sin(angle + .48))
    d.polygon([(x2, y2), left, right], fill=color)


# Main heading
centered("VEGA · PIPELINE TỔNG QUAN", W // 2, 48, title_font, INK)
centered("Gán nhãn công bố môi trường GRI 301–308 cho báo cáo tiếng Việt", W // 2, 125, regular, MUTED)

# Offline preparation and evaluation lane
d.rounded_rectangle((70, 205, 1730, 690), radius=34, fill="#EAF2EE", outline="#D3DFDA", width=3)
d.text((110, 230), "A  CHUẨN BỊ DỮ LIỆU & ĐÁNH GIÁ", font=section_font, fill=GREEN)
offline = [
    ((110, 325, 455, 555), "Workbook đã gán nhãn", "data/raw · nguồn nhãn\nđã được kiểm tra"),
    ((520, 325, 865, 555), "D2 · Chuẩn hóa", "Đọc sheet Blocks\ntạo samples.jsonl.gz"),
    ((930, 325, 1275, 555), "Chia tập", "Theo doanh nghiệp:\ntrain · calibration\nvalidation · test"),
    ((1340, 325, 1685, 555), "Nguồn cho runtime", "Baseline · thẻ GRI\nngưỡng · ví dụ\nKB / taxonomy"),
]
for box, heading, body in offline:
    card(box, heading, body, fill=WHITE, accent=GREEN, heading_size=regular, body_size=tiny)
for x in (455, 865, 1275):
    arrow((x + 8, 440), (x + 55, 440))
centered("Validation chọn policy; test giữ độc lập để báo cáo", W // 2, 615, small, MUTED)

# Runtime lane
d.rounded_rectangle((70, 730, 1730, 2350), radius=34, fill=WHITE, outline="#D3DFDA", width=3)
d.text((110, 755), "B  GÁN NHÃN MỘT FILE · STREAMLIT HOẶC CLI", font=section_font, fill=GREEN)

cx = W // 2
main_w = 720
left = cx - main_w // 2
right = cx + main_w // 2
runtime_cards = [
    (840, "1 · File Excel", "Sheet Blocks · nội dung, mã block, trang và tiêu đề"),
    (1005, "2 · Đọc file & dựng knowledge", "Loại document_id của file khỏi pool để tránh tự học thuộc"),
    (1170, "3 · Lọc block môi trường", "Baseline p_env đã hiệu chỉnh + các cue môi trường mạnh"),
    (1335, "4 · Tạo candidate", "Retriever phân cấp theo standard + điểm baseline\nGiữ dự phòng toàn cục · tối đa theo policy"),
]
for y, heading, body in runtime_cards:
    card((left, y, right, y + 130), heading, body, fill=PALE_GREEN, accent=GREEN,
         heading_size=regular, body_size=tiny)
for y in (970, 1135, 1300):
    arrow((cx, y), (cx, y + 28))

# Context side note to prompt stage
card((105, 1370, 490, 1585), "Context block kề", "Có ID nguồn và trang\nHỗ trợ hiểu ngữ cảnh / review\nKhông thay evidence target",
     fill=GOLD, accent=GOLD_INK, heading_size=regular, body_size=tiny)
card((left, 1510, right, 1660), "5 · Prompt có cấu trúc", "Đường dẫn taxonomy · cặp mã dễ nhầm · ví dụ\nEvidence target và context được tách riêng",
     fill=BLUE, accent=PALE_BLUE, heading_size=regular, body_size=tiny)
arrow((cx, 1465), (cx, 1510))
arrow((490, 1475), (left, 1575), color=GOLD_INK, dashed=True, width=4)

# Model mode choices
card((410, 1740, 850, 1900), "LLM bật", "Gemma / Ollama\nChọn nhãn + assessment từng mã",
     fill="#EEF4FC", accent=PALE_BLUE, heading_size=regular, body_size=tiny)
card((950, 1740, 1390, 1900), "LLM tắt", "Baseline tạo nhãn đề xuất\nKhông gọi Ollama",
     fill="#F1F3F2", accent="#76827D", heading_size=regular, body_size=tiny)
arrow((cx, 1660), (cx, 1715))
arrow((cx, 1715), (630, 1740), color=PALE_BLUE)
arrow((cx, 1715), (1170, 1740), color="#76827D")

# Merge and validation
card((left, 1950, right, 2115), "6 · M6 hậu kiểm theo từng mã", "Schema / candidate · evidence nguyên văn trong target\nRule riêng theo disclosure · context-only → review",
     fill=PALE_GREEN, accent=GREEN, heading_size=regular, body_size=tiny)
arrow((630, 1900), (630, 1925), color=PALE_BLUE)
arrow((1170, 1900), (1170, 1925), color="#76827D")
d.line((630, 1925, 1170, 1925), fill=LINE, width=5)
arrow((cx, 1925), (cx, 1950))

# Decisions and files
card((105, 2160, 590, 2300), "Nhãn đề xuất", "Đủ evidence target + qua rule", fill=PALE_GREEN, accent=GREEN,
     heading_size=regular, body_size=tiny)
card((657, 2160, 1142, 2300), "Cần review", "Thiếu căn cứ / cần người kiểm tra", fill=GOLD, accent=GOLD_INK,
     heading_size=regular, body_size=tiny)
card((1210, 2160, 1695, 2300), "Bị chặn", "Mâu thuẫn / không qua hậu kiểm", fill=ROSE, accent=ROSE_INK,
     heading_size=regular, body_size=tiny)
arrow((cx, 2115), (cx, 2135))
d.line((cx, 2135, 347, 2135), fill=LINE, width=5)
d.line((cx, 2135, 1452, 2135), fill=LINE, width=5)
arrow((347, 2135), (347, 2160))
arrow((900, 2135), (900, 2160))
arrow((1452, 2135), (1452, 2160))

# Footer output note
centered("Xuất: *_gri_labeled.xlsx (nhãn chính)  ·  *_gri_details.xlsx (audit từng block / mã)",
         W // 2, 2355, tiny, MUTED)

im.save(OUT, optimize=True)
print(OUT.as_posix().encode("ascii", "backslashreplace").decode("ascii"))
