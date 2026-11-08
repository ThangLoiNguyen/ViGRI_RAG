"""Luật hậu kiểm theo quy ước gán nhãn (cây quyết định), dùng chung cho gán theo câu và gán theo block.

Cây quyết định:
  B0 chi phí, giá cả, thị trường -> NONE | B1 không về môi trường -> NONE
  B2 không có kết quả/số liệu/biện pháp đã thực hiện (cam kết, mục tiêu, khẳng định chung) -> ENV
  B3 chọn nhánh 301-308 | B4 khớp mã -> GRI 30x-y, không khớp -> GRI 30x
"""
import re

from vigri.common import norm_text, to_standard

# Từ khóa chủ đề của từng nhánh: câu gán nhánh/mã nào phải chứa ít nhất một từ khóa của nhánh đó
STANDARD_TOPIC_WORDS = {
    "GRI 301": ["nguyên vật liệu", "nguyên liệu", "vật liệu", "bao bì", "tái chế", "gỗ", "sợi", "giấy", "nhựa",
                "đóng gói", "material"],
    "GRI 302": ["năng lượng", "điện", "kwh", "mwh", "nhiên liệu", "dầu", "than", "gas", "khí đốt", "sinh khối",
                "mặt trời", "energy"],
    "GRI 303": ["nước", "water"],
    "GRI 304": ["đa dạng sinh học", "sinh cảnh", "rừng", "cây xanh", "trồng cây", "bảo tồn", "hệ sinh thái",
                "động vật hoang dã", "biodiversity"],
    "GRI 305": ["phát thải", "khí nhà kính", "knk", "co2", "carbon", "các-bon", "khí thải", "net zero",
                "trung hòa", "bụi", "nox", "sox", "emission"],
    "GRI 306": ["chất thải", "rác", "phế liệu", "phế phẩm", "bùn", "tái chế", "waste"],
    "GRI 307": ["pháp luật", "quy định", "tuân thủ", "vi phạm", "xử phạt", "giấy phép", "qcvn", "compliance"],
    "GRI 308": ["nhà cung cấp", "chuỗi cung ứng", "đối tác cung ứng", "supplier"],
}


def topic_mismatch(text, code):
    """True nếu câu không chứa từ khóa nào của nhánh GRI được gán (dấu hiệu gán bừa)."""
    words = STANDARD_TOPIC_WORDS.get(to_standard(code)) if code else None
    return bool(words) and not any(w in norm_text(text) for w in words)


# Câu cam kết / mục tiêu tương lai (quy ước: -> ENV) và dấu hiệu kết quả đã đạt
COMMIT_RE = re.compile(r"cam kết|đặt mục tiêu|mục tiêu|phấn đấu|lộ trình|định hướng|kế hoạch|dự kiến|hướng tới|\bsẽ\b")
REALIZED_RE = re.compile(r"\bđã\b|\bđạt\b|so với|tiêu thụ|tiết kiệm được|giảm được|được chứng nhận|"
                         r"trong năm (?:19|20)\d\d|năm (?:19|20)\d\d,")
# Nguyên liệu có khối lượng (quy ước GRI 301-1): "410.000 tấn sữa tươi nguyên liệu"
MATERIAL_QTY_RE = re.compile(r"\d[\d.,]*\s*(?:nghìn |triệu )?(?:tấn|kg|m3|m³|lít|kiện)\b[^.;]{0,50}?"
                             r"(?:nguyên liệu|nguyên vật liệu|vật liệu|thức ăn|nông sản|gỗ|bông|sợi|bao bì)")


# Khẳng định chung không số liệu: "luôn tuân thủ...", "luôn thực hiện tốt các biện pháp bảo vệ môi trường"
GENERAL_CLAIM_RE = re.compile(r"\bluôn(?: luôn)?\b[^.;]{0,25}(?:tuân thủ|thực hiện|quan tâm|coi trọng|chú trọng|"
                              r"đảm bảo|bảo đảm|nỗ lực|ý thức|đề cao|cam kết)")


def is_commitment(text):
    """B2 = Không: câu chỉ nói cam kết/mục tiêu/kế hoạch, hoặc khẳng định chung ("luôn tuân thủ...")
    mà không kèm kết quả đã đạt hay số liệu."""
    t = norm_text(text)
    if REALIZED_RE.search(t):
        return False
    if COMMIT_RE.search(t):
        return True
    return bool(GENERAL_CLAIM_RE.search(t)) and not re.search(r"\d", t)


def mentions_material_quantity(text):
    return bool(MATERIAL_QTY_RE.search(norm_text(text)))


