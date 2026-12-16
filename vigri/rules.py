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


def topic_supported(text, code):
    """True khi chính ``text`` có tín hiệu từ vựng của nhánh GRI.

    Khác ``topic_mismatch``, hàm này không miễn kiểm tra cho mảnh văn bản ngắn.
    Nó được dùng làm evidence gate: context/tiêu đề có thể giúp hiểu target,
    nhưng không được thay thế bằng chứng phải nằm trong target.
    """
    std = to_standard(code) if code else None
    return bool(std in STANDARD_TOPIC_WORDS and _topic_re(std).search(norm_text(text)))


# Câu cam kết / mục tiêu tương lai (quy ước: -> ENV) và dấu hiệu kết quả đã đạt
COMMIT_RE = re.compile(r"cam kết|đặt mục tiêu|mục tiêu|phấn đấu|lộ trình|định hướng|kế hoạch|dự kiến|hướng tới|\bsẽ\b")
REALIZED_RE = re.compile(r"\bđã\b|\bđạt\b|so với|tiêu thụ|tiết kiệm được|giảm được|được chứng nhận|"
                         r"trong năm (?:19|20)\d\d|năm (?:19|20)\d\d,")
FUTURE_RE = re.compile(r"mục tiêu|kế hoạch|dự kiến|hướng tới|lộ trình|phấn đấu|\bsẽ\b|đến năm\s*(?:19|20)\d\d")
REALIZED_REDUCTION_RE = re.compile(
    r"\bđã\b[^.;]{0,80}(?:giảm|tiết kiệm)|(?:giảm|tiết kiệm)\s+được|kết quả[^.;]{0,60}(?:giảm|tiết kiệm)|"
    r"giúp\s+(?:giảm|tiết kiệm)|(?:giảm|tiết kiệm)[^.;]{0,50}\bso với\b"
)
# Nguyên liệu có khối lượng (quy ước GRI 301-1): "410.000 tấn sữa tươi nguyên liệu"
_MATERIAL_TERMS = (r"nguyên liệu|nguyên vật liệu|vật liệu|thức ăn|nông sản|gỗ|bông|sợi|bao bì")
_MATERIAL_UNITS = r"(?:tấn|kg|m3|m³|lít|kiện)"
MATERIAL_QTY_RE = re.compile(
    rf"(?:\d[\d.,]*\s*(?:nghìn |triệu )?{_MATERIAL_UNITS}\b[^.;]{{0,60}}(?:{_MATERIAL_TERMS})"
    rf"|(?:{_MATERIAL_TERMS})[^.;]{{0,60}}\d[\d.,]*\s*(?:nghìn |triệu )?{_MATERIAL_UNITS}\b)"
)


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


def is_future_only(text):
    """Có tín hiệu mục tiêu tương lai nhưng không có kết quả giảm đã đạt độc lập."""
    t = norm_text(text)
    return bool(FUTURE_RE.search(t) and not REALIZED_REDUCTION_RE.search(t))


def mentions_material_quantity(text):
    return bool(MATERIAL_QTY_RE.search(norm_text(text)))


# ---------------------------------------------------------------------------
# Cổng bằng chứng theo từng disclosure
#
# Candidate/RAG chỉ cho biết mã nào "gần" văn bản. Các luật dưới đây
# kiểm tra target có đủ thông tin tối thiểu theo yêu cầu công bố hay không.
# Chúng cố ý precision-first: không đủ bằng chứng thì hạ về STANDARD/ENV
# thay vì đoán mã con.
NUMBER_RE = re.compile(r"\d[\d.,]*")
PHYSICAL_UNIT_RE = re.compile(
    r"(?<!\w)(?:tấn|kg|g|m3|m³|lít|lít|kj|mj|gj|tj|kwh|mwh|gwh|nm3|nm³|tco2e?|kgco2e?)(?!\w)"
)
ENERGY_UNIT_RE = re.compile(r"(?<!\w)(?:mmbtu|ktoe|mtoe|toe|btu|kcal|kj|mj|gj|tj|kwh|mwh|gwh|nm3|nm³|lít)(?!\w)")
WATER_UNIT_RE = re.compile(r"(?<!\w)(?:m3|m³|lít|lít)(?!\w)")
MASS_UNIT_RE = re.compile(r"(?<!\w)(?:tấn|kg|g)(?!\w)")
GHG_UNIT_RE = re.compile(r"(?<!\w)(?:tấn|kg)?\s*(?:co2e?|tco2e?|kgco2e?)(?!\w)")


def _has_number_and(text, pattern):
    t = norm_text(text)
    return bool(NUMBER_RE.search(t) and pattern.search(t))


def has_environmental_measurement(text):
    """Nhận diện dòng bảng/OCR ngắn có số đo môi trường.

    Ví dụ ``Nước (m3): 41.435`` và ``Dầu DO (lít): 800`` phải qua bộ
    lọc dù xác suất baseline thấp.
    """
    t = norm_text(text)
    if not NUMBER_RE.search(t):
        return False
    water = "nước" in t and WATER_UNIT_RE.search(t)
    energy = re.search(r"\b(?:điện|dầu\s*do|nhiên liệu|xăng|gas|than)\b", t) and ENERGY_UNIT_RE.search(t)
    emission = re.search(r"\b(?:co2|khí nhà kính|phát thải)\b", t) and (GHG_UNIT_RE.search(t) or MASS_UNIT_RE.search(t))
    waste = re.search(r"\b(?:chất thải|rác|phế liệu|bùn|tro|xỉ)\b", t) and (MASS_UNIT_RE.search(t) or WATER_UNIT_RE.search(t))
    return bool(water or energy or emission or waste)


def business_only_non_environmental(text):
    """B0: loại ngữ cảnh kinh doanh dù có từ ``nguyên liệu/năng lượng``.

    Luật không chặn số đo vật lý, tái chế, chất thải, phát thải hoặc
    biện pháp tiết kiệm thực sự.
    """
    t = norm_text(text)
    explicit_environment = re.search(
        r"môi trường|phát thải|khí nhà kính|co2|carbon|nước thải|chất thải|rác thải|"
        r"tái chế|tái sử dụng|tiết kiệm (?:điện|năng lượng)|iso\s*14001|xử lý nước|"
        r"đa dạng sinh học|bảo tồn", t)
    if explicit_environment or has_environmental_measurement(t) or mentions_material_quantity(t):
        return False
    # "nguồn năng lượng cho tinh thần/cảm xúc" không phải năng lượng GRI 302.
    if "năng lượng" in t and re.search(r"cảm xúc|tinh thần|tin vào bản thân|tích cực", t):
        return True
    business = re.search(
        r"giá (?:nguyên|vật)|giá thành|chi phí|doanh thu|lợi nhuận|thị trường|cạnh tranh|"
        r"mua sắm|mua,? nhập|dự trữ|tồn kho|đứt gãy chuỗi cung ứng|năng suất|"
        r"nhà cung (?:cấp|ứng)|kế hoạch kinh doanh|sức cạnh tranh", t)
    ambiguous_topic = re.search(r"nguyên vật liệu|nguyên liệu|vật liệu|năng lượng|chuỗi cung ứng", t)
    return bool(business and ambiguous_topic)


def social_work_environment_only(text):
    """Loại nghĩa 'môi trường làm việc/lao động' khi không có tín hiệu môi trường tự nhiên."""
    t = norm_text(text)
    if not re.search(r"môi trường (?:làm việc|lao động)|điều kiện lao động", t):
        return False
    natural = re.search(
        r"phát thải|khí nhà kính|co2|carbon|nước thải|nguồn nước|chất thải|rác|tái chế|năng lượng|"
        r"điện tiêu thụ|đa dạng sinh học|hệ sinh thái|ô nhiễm|khí thải|nguyên vật liệu", t)
    return not bool(natural)


def disclosure_requirements_met(text, code):
    """Trả ``(ok, reason)`` cho yêu cầu tối thiểu của một mã runtime.

    Đây không thay thế LLM; nó là cổng chống over-label sau LLM.
    """
    t = norm_text(text)
    number = bool(NUMBER_RE.search(t))
    pct = bool(re.search(r"\d[\d.,]*\s*%|tỷ lệ|tỷ trọng", t))
    implemented = bool(re.search(r"\bđã\b|trong năm|thực hiện|triển khai|lắp đặt|áp dụng|đầu tư|xây dựng|vận hành", t))

    # GRI 302-4 requires an achieved reduction in energy consumption. A number
    # elsewhere in the paragraph (for example CO2 avoided or solar generation)
    # must not satisfy the amount requirement by proximity alone.
    energy_reduction_amount = bool(
        re.search(r"(?:giảm|cắt giảm|tiết kiệm|mức giảm)[^.;!?]{0,35}\d[\d.,]*\s*%[^.;!?]{0,24}(?:điện|năng lượng|nhiên liệu)", t)
        or re.search(r"(?:giảm|cắt giảm|tiết kiệm|mức giảm)[^.;!?]{0,35}\d[\d.,]*\s*"
                     r"(?:kwh|mwh|gwh|mj|gj|tj|kcal|lít|lit|m3|nm3)[^.;!?]{0,24}"
                     r"(?:điện|năng lượng|nhiên liệu|xăng|dầu|than|gas|khí)", t)
        or re.search(r"(?:điện|năng lượng|nhiên liệu)[^.;!?]{0,24}"
                     r"(?:giảm|cắt giảm|tiết kiệm)[^.;!?]{0,20}\d[\d.,]*\s*%", t)
    )
    if not energy_reduction_amount:
        # Reports commonly phrase achieved savings as “năng lượng tiết kiệm ...
        # 1.150.000 MMBTU” or put the reduction after the measured energy term.
        # Accept only when energy, a reduction cue, and a quantity occur in one
        # bounded local window; future-only claims are rejected below.
        reduction_cues = list(re.finditer(r"giảm|cắt giảm|tiết kiệm|mức giảm", t))
        for match in reduction_cues:
            window = t[max(0, match.start() - 120):min(len(t), match.end() + 120)]
            following = t[match.end():match.end() + 55]
            if re.match(r"\s*(?:lượng )?(?:phát thải|khí nhà kính|co2|carbon)", following):
                continue
            has_energy = bool(re.search(r"điện|năng lượng|nhiên liệu|xăng|dầu|than|gas", window))
            has_quantity = bool(NUMBER_RE.search(window) and
                                (ENERGY_UNIT_RE.search(window) or re.search(r"\d[\d.,]*\s*%", window)))
            if has_energy and has_quantity:
                energy_reduction_amount = True
                break

    # For 303-1 require a water-specific interaction. Generic actions such as
    # "tiết kiệm năng lượng" elsewhere in a paragraph are not water evidence.
    water_interaction = bool(
        re.search(r"(?:khai thác|rút|lấy|sử dụng|tiêu thụ|tuần hoàn|tái sử dụng|"
                  r"tiết kiệm|quản lý|theo dõi|giám sát|định mức)[^.;!?]{0,24}"
                  r"(?:nguồn nước|tài nguyên nước|nước)", t)
        or re.search(r"(?:tác động|ảnh hưởng|rủi ro|phụ thuộc)[^.;!?]{0,35}nước", t)
        or re.search(r"(?:nước)[^.;!?]{0,24}(?:khai thác|được sử dụng|tiêu thụ|tuần hoàn|"
                     r"tái sử dụng|được tiết kiệm|được quản lý|được theo dõi|định mức)", t)
        or re.search(r"lưu vực|khan hiếm nước|căng thẳng nước|water stress", t)
    )

    checks = {
        "GRI 301-1": bool(re.search(r"nguyên (?:vật )?liệu|vật liệu|bao bì|nhựa|gỗ|giấy|hóa chất", t)
                          and _has_number_and(t, PHYSICAL_UNIT_RE)),
        "GRI 301-2": bool(re.search(r"nguyên (?:vật )?liệu|vật liệu|nhựa|phế liệu", t)
                          and re.search(r"tái chế|tái sử dụng", t) and (pct or _has_number_and(t, MASS_UNIT_RE))),
        "GRI 301-3": bool(re.search(r"sản phẩm|bao bì|đóng gói", t)
                          and re.search(r"thu hồi|hoàn trả", t) and (pct or number)),
        "GRI 302-1": bool(re.search(r"điện|năng lượng|nhiên liệu|dầu\s*do|xăng|than|gas|hơi nước|mặt trời", t)
                          and _has_number_and(t, ENERGY_UNIT_RE)),
        "GRI 302-3": bool(re.search(r"cường độ năng lượng|năng lượng[^.;]{0,40}(?:trên|mỗi)\s+(?:sản phẩm|doanh thu|đơn vị)", t)
                          and number),
        "GRI 302-4": bool(energy_reduction_amount and not is_future_only(t)),
        "GRI 303-1": water_interaction,
        "GRI 303-2": bool(re.search(r"nước thải|nước xả", t)
                          and re.search(r"xử lý|quy chuẩn|tiêu chuẩn|chất lượng|kiểm soát", t)),
        # 303-3 is water withdrawal. A measured amount of water consumption is
        # not enough; require an input/source cue to separate it from 303-4/303-5.
        "GRI 303-3": bool(re.search(r"nước", t) and _has_number_and(t, WATER_UNIT_RE)
                          and re.search(r"khai thác|rút nước|lấy nước|nước cấp|nguồn nước|water withdrawal|withdrawn", t)
                          and not re.search(r"nước thải|nước xả", t)),
        "GRI 303-4": bool(re.search(r"nước thải|nước xả|xả nước", t) and _has_number_and(t, WATER_UNIT_RE)),
        "GRI 303-5": bool(re.search(r"nước", t) and re.search(r"tiêu thụ|sử dụng|tái sử dụng", t)
                          and (_has_number_and(t, WATER_UNIT_RE) or pct)),
        "GRI 304-2": bool(re.search(r"đa dạng sinh học|hệ sinh thái|sinh cảnh|loài|động vật hoang dã|thực vật", t)
                          and (re.search(r"tác động|ảnh hưởng|suy giảm|mất sinh cảnh|phục hồi", t)
                               or re.search(r"\bđã\b|xây dựng|triển khai|thực hiện", t)
                               and re.search(r"bảo vệ|bảo tồn|vùng đệm|phục hồi", t))),
        "GRI 305-1": bool(re.search(r"scope\s*1|phạm vi\s*1|phát thải trực tiếp", t) and number and GHG_UNIT_RE.search(t)),
        "GRI 305-2": bool(re.search(r"scope\s*2|phạm vi\s*2|phát thải gián tiếp[^.;]{0,40}(?:điện|năng lượng)|"
                                    r"phát thải[^.;]{0,40}điện (?:mua|lưới)", t)
                          and number and GHG_UNIT_RE.search(t)),
        "GRI 305-3": bool(re.search(r"scope\s*3|phạm vi\s*3|phát thải gián tiếp khác|chuỗi giá trị", t)
                          and number and GHG_UNIT_RE.search(t)),
        "GRI 305-5": bool(re.search(r"giảm|cắt giảm|tránh phát thải", t)
                          and re.search(r"co2|khí nhà kính|phát thải", t) and (number or pct)
                          and not is_future_only(t)
                          and (REALIZED_REDUCTION_RE.search(t) or not FUTURE_RE.search(t))),
        "GRI 305-7": bool(re.search(r"phát thải|khí thải|quan trắc|bụi|nox|sox|voc", t)
                          and re.search(r"nox|sox|bụi|voc|pop|hap|pm\b|hạt bụi", t)
                          and number and _has_number_and(t, MASS_UNIT_RE)),
        "GRI 306-1": bool(re.search(r"chất thải|rác|phế liệu|bùn|tro|xỉ", t)
                          and re.search(r"phát sinh|nguồn phát sinh|tác động|ảnh hưởng", t)),
        "GRI 306-2": bool(re.search(r"chất thải|rác|phế liệu|phế phẩm|bao bì|bùn|tro|xỉ", t)
                          and re.search(r"phân loại|thu gom|xử lý|quản lý|giảm thiểu|hạn chế|ngăn ngừa|"
                                        r"tái sử dụng|tái chế|chuyển giao|tiết giảm", t)),
        "GRI 306-3": bool(re.search(r"chất thải|rác|phế liệu|phế phẩm|bùn|tro|xỉ", t)
                          and re.search(r"phát sinh|tổng", t) and _has_number_and(t, MASS_UNIT_RE)),
        "GRI 306-4": bool(re.search(r"chất thải|rác|phế liệu|phế phẩm|bùn|tro|xỉ", t)
                          and re.search(r"tái sử dụng|tái chế|thu hồi|chuyển hướng", t)
                          and (_has_number_and(t, MASS_UNIT_RE) or pct)),
        "GRI 306-5": bool(re.search(r"chất thải|rác|phế liệu|bùn|tro|xỉ", t)
                          and re.search(r"chôn lấp|thiêu đốt|tiêu hủy|thải bỏ", t) and _has_number_and(t, MASS_UNIT_RE)),
        "GRI 307-1": bool(re.search(r"môi trường", t)
                          and re.search(r"vi phạm|không vi phạm|xử phạt|tiền phạt|không bị phạt|chế tài", t)),
        "GRI 308-1": bool(re.search(r"nhà cung cấp|nhà cung ứng", t)
                          and re.search(r"sàng lọc|đánh giá|lựa chọn", t)
                          and re.search(r"tiêu chí môi trường|môi trường", t)),
        "GRI 308-2": bool(re.search(r"nhà cung cấp|nhà cung ứng|chuỗi cung ứng", t)
                          and re.search(r"tác động môi trường|vi phạm môi trường|khắc phục|chấm dứt hợp đồng", t)),
    }
    if code not in checks:
        return True, "chưa có cổng chuyên biệt cho mã; cần review ngữ nghĩa thủ công"
    ok = checks[code]
    if code in {"GRI 303-1", "GRI 303-2", "GRI 305-7"} and is_future_only(t):
        return False, "target chỉ mô tả kế hoạch/triển khai tương lai, chưa xác nhận hoạt động hoặc kết quả đã có"
    return ok, "đủ yêu cầu tối thiểu" if ok else "thiếu số liệu/phạm vi/biện pháp đúng yêu cầu mã"
