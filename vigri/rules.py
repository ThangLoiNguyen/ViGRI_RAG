"""Luật hậu kiểm theo quy ước gán nhãn của nhóm (cây quyết định), dùng cho nhãn LLM ở mức block.

Cây quyết định:
  B0 chi phí, giá cả, thị trường -> NONE | B1 không về môi trường -> NONE
  B2 không có kết quả/số liệu/biện pháp đã thực hiện (cam kết, mục tiêu, khẳng định chung) -> ENV
  B3 chọn nhánh 301-308 | B4 khớp mã -> GRI 30x-y, không khớp -> GRI 30x
"""
import re

from vigri.common import norm_text, to_standard

# Từ khóa chủ đề của từng nhánh: câu gán nhánh/mã nào phải chứa ít nhất một từ khóa của nhánh đó
STANDARD_TOPIC_WORDS = {
    "GRI 301": ["khí thiên nhiên", "nm3", "phế liệu", "nguyên vật liệu", "nguyên liệu", "vật liệu", "vật tư", "bao bì", "tái chế", "tái sử dụng", "gỗ", "sợi",
                "bông", "vải", "giấy", "nhựa", "đóng gói", "thức ăn", "mía", "đường", "sữa", "đậu", "ngô", "lúa",
                "gạo", "cà phê", "chè", "tôm", "cá", "thủy sản", "con giống", "phân bón", "hóa chất", "nông sản",
                "thép", "phôi", "quặng", "xi măng", "clinker", "tấn", "khối lượng", "material"],
    "GRI 302": ["khí thiên nhiên", "nm3", "nồi hơi", "đốt than", "năng lượng", "điện", "kwh", "mwh", "gwh", "nhiên liệu", "dầu", "xăng", "than", "gas", "khí đốt",
                "lpg", "cng", "sinh khối", "bã mía", "trấu", "củi", "mặt trời", "lò hơi", "hơi nước", "biến tần",
                "led", "tiết kiệm", "energy"],
    "GRI 303": ["m3", "nước", "water"],
    "GRI 304": ["đa dạng sinh học", "sinh cảnh", "rừng", "cây", "bảo tồn", "hệ sinh thái", "sinh thái", "động vật",
                "thực vật", "san hô", "ngập mặn", "biodiversity"],
    "GRI 305": ["ống khói", "khói", "nồi hơi", "đốt than", "quan trắc tự động", "htqt", "phát thải", "khí nhà kính", "knk", "co2", "carbon", "các-bon", "khí thải", "net zero", "trung hòa",
                "bụi", "nox", "sox", "mùi", "không khí", "biogas", "emission"],
    "GRI 306": ["chất thải", "rác", "phế liệu", "phế phẩm", "phụ phẩm", "bùn", "tro", "xỉ", "tái chế", "thu gom",
                "xử lý", "chôn lấp", "waste"],
    "GRI 307": ["pháp luật", "quy định", "tuân thủ", "vi phạm", "xử phạt", "phạt", "giấy phép", "qcvn", "đánh giá tác động",
                "đtm", "thanh tra", "kiểm tra", "compliance"],
    "GRI 308": ["nhà cung cấp", "nhà cung ứng", "chuỗi cung ứng", "đối tác", "đại lý", "nông hộ", "supplier"],
}


_TOPIC_RE = {}


def _topic_re(std):
    """Regex so khớp NGUYÊN TỪ (tránh "cá" khớp vào "các", "rác" khớp vào "trác")."""
    if std not in _TOPIC_RE:
        words = sorted(STANDARD_TOPIC_WORDS[std], key=len, reverse=True)
        _TOPIC_RE[std] = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, words)) + r")(?!\w)")
    return _TOPIC_RE[std]


def topic_mismatch(text, code, context=""):
    """True nếu câu (và ngữ cảnh mục/tiêu đề) không chứa từ khóa nào của nhánh GRI được gán.
    Câu quá ngắn hoặc chủ yếu là số (mảnh vụn từ bảng) -> không đủ thông tin để kết luận -> False."""
    std = to_standard(code) if code else None
    if std not in STANDARD_TOPIC_WORDS:
        return False
    t = norm_text(text)
    letters = sum(c.isalpha() for c in t)
    if len(t) < 50 or letters < 0.5 * len(t):
        return False
    return not _topic_re(std).search(t + " " + norm_text(context))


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
