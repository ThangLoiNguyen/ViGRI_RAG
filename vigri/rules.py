"""Các cổng hậu kiểm dùng thư viện GRI runtime làm nguồn chuẩn duy nhất.

Phân biệt mã GRI được quyết định theo mô tả, yêu cầu báo cáo, cue đưa vào,
ghi chú loại trừ và lưu ý chống nhầm trong ``gri_env_standards.json``.
Các hàm ở đây chỉ kiểm tra tính toàn vẹn và mức liên quan của evidence; không
chép thêm bộ tiêu chí disclosure riêng vào mã nguồn.
"""
import re
from functools import lru_cache

from vigri.common import load_standards, norm_text, to_standard

NUMBER_RE = re.compile(r"\d[\d.,]*")
MEASUREMENT_UNIT_RE = re.compile(
    r"(?<!\w)(?:tấn|kg|g|m3|m³|lít|kj|mj|gj|tj|kwh|mwh|gwh|nm3|nm³|"
    r"tco2e?|kgco2e?|mmbtu|ktoe|mtoe|toe|btu|kcal|%)(?!\w)", re.I)
COMMIT_RE = re.compile(
    r"cam kết|đạt mục tiêu|mục tiêu|phấn đấu|lộ trình|định hướng|kế hoạch|dự kiến|hướng tới|\bsẽ\b")
REALIZED_RE = re.compile(
    r"\bđã\b|\bđạt\b|so với|tiêu thụ|tiết kiệm được|giảm được|được chứng nhận|"
    r"trong năm (?:19|20)\d\d|năm (?:19|20)\d\d,")
FUTURE_RE = re.compile(r"mục tiêu|kế hoạch|dự kiến|hướng tới|lộ trình|phấn đấu|\bsẽ\b|đến năm\s*(?:19|20)\d\d")
REALIZED_REDUCTION_RE = re.compile(
    r"\bđã\b[^.;]{0,80}(?:giảm|tiết kiệm)|(?:giảm|tiết kiệm)\s+được|"
    r"kết quả[^.;]{0,60}(?:giảm|tiết kiệm)|giúp\s+(?:giảm|tiết kiệm)|"
    r"(?:giảm|tiết kiệm)[^.;]{0,50}\bso với\b")
GENERAL_CLAIM_RE = re.compile(
    r"\bluôn(?: luôn)?\b[^.;]{0,25}(?:tuân thủ|thực hiện|quan tâm|coi trọng|chú trọng|"
    r"đảm bảo|bảo đảm|nỗ lực|ý thức|đề cao|cam kết)")
BUSINESS_RE = re.compile(
    r"giá (?:nguyên|vật)|giá thành|chi phí|doanh thu|lợi nhuận|thị trường|cạnh tranh|"
    r"mua sắm|mua,? nhập|dự trữ|tồn kho|đứt gãy chuỗi cung ứng|năng suất|"
    r"nhà cung (?:cấp|ứng)|kế hoạch kinh doanh|sức cạnh tranh")
SOCIAL_WORK_RE = re.compile(r"môi trường (?:làm việc|lao động)|điều kiện lao động")
PHYSICAL_CUE_RE = re.compile(r"\b(?:tấn|kg|g|m3|m³|lít|kwh|mwh|gwh|nm3|nm³|tco2e?|%|mmbtu)\b", re.I)
STOP_WORDS = {"và", "hoặc", "các", "của", "trong", "theo", "được", "về", "cho", "tại", "đến",
              "tiêu", "thụ", "sử", "dụng", "lượng", "quản", "lý", "mục"}


@lru_cache(maxsize=1)
def _library():
    """Taxonomy runtime loaded from the project library, never duplicated here."""
    return {row["gri_code"]: row for row in load_standards()}


def _cards(library_cards=None):
    canonical = _library()
    if not isinstance(library_cards, dict):
        return canonical
    # Runtime/model cards may add corpus support statistics, but GRI meanings and
    # decision cues always come from the canonical taxonomy library.
    merged = {code: dict(card) for code, card in library_cards.items()
              if code in canonical and isinstance(card, dict)}
    library_fields = ("gri_code", "standard", "version", "title_en", "title_vi", "description",
                      "reporting_requirements", "inclusion_cues", "exclusion_notes",
                      "library_anti_confusion_note", "library_status", "guidance_scope")
    for code, source in canonical.items():
        target = merged.setdefault(code, {})
        for field in library_fields:
            if field in source:
                target[field] = source[field]
    return merged


def _cue_matches(text, cue):
    t, c = norm_text(text), norm_text(cue)
    # Reports commonly call natural gas "khí thiên nhiên" while library
    # energy examples use the broader fuel term.
    t = re.sub(r"khí (?:thiên nhiên|tự nhiên)", "nhiên liệu", t)
    if not c:
        return False
    if c in t:
        return True
    cue_tokens = {x for x in re.findall(r"\w+", c) if x not in STOP_WORDS and len(x) > 1}
    if len(cue_tokens) < 2:
        return False
    text_tokens = set(re.findall(r"\w+", t))
    hits = len(cue_tokens & text_tokens)
    return hits >= 2 and hits / len(cue_tokens) >= 2 / 3


def _standard_cards(code, library_cards=None):
    standard = to_standard(code) if code else None
    return [card for key, card in _cards(library_cards).items()
            if to_standard(key) == standard]


def _card_text_cues(card):
    return list(card.get("inclusion_cues") or [])


def topic_mismatch(text, code, context="", library_cards=None):
    """True when substantial target/context text misses every runtime-library cue."""
    if not code:
        return False
    normalized = norm_text(text or "")
    if len(normalized) < 50 or sum(c.isalpha() for c in normalized) < 0.5 * len(normalized):
        return False
    probe = f"{text or ''} {context or ''}"
    cues = [cue for card in _standard_cards(code, library_cards) for cue in _card_text_cues(card)]
    return bool(cues) and not any(_cue_matches(probe, cue) for cue in cues)


def topic_supported(text, code, library_cards=None):
    """Topic relevance is derived solely from the selected runtime library card(s)."""
    if not code:
        return False
    cards = _cards(library_cards)
    card = cards.get(code)
    if card:
        return any(_cue_matches(text, cue) for cue in _card_text_cues(card))
    return any(_cue_matches(text, cue) for row in _standard_cards(code, cards)
               for cue in _card_text_cues(row))


def is_commitment(text):
    """Detect language form only; whether it qualifies for a code follows its library card."""
    t = norm_text(text)
    if REALIZED_RE.search(t):
        return False
    return bool(COMMIT_RE.search(t) or (GENERAL_CLAIM_RE.search(t) and not re.search(r"\d", t)))


def is_future_only(text):
    t = norm_text(text)
    return bool(FUTURE_RE.search(t) and not REALIZED_REDUCTION_RE.search(t))


def _quantity_matches_library(text, cards):
    t = norm_text(text)
    if not NUMBER_RE.search(t) or not PHYSICAL_CUE_RE.search(t):
        return False
    return any(_cue_matches(t, cue) for card in cards.values() for cue in _card_text_cues(card))


def mentions_material_quantity(text):
    """Recognize a measured resource/material only through runtime-library cues."""
    library = _library()
    return _quantity_matches_library(text, {
        code: card for code, card in library.items()
        if card.get("standard") in {"GRI 301", "GRI 302", "GRI 303"}
    })


def has_environmental_measurement(text):
    """Numeric evidence with a unit and a cue found in the runtime GRI library."""
    return _quantity_matches_library(text, _library())


def business_only_non_environmental(text):
    """Filter business-only statements unless runtime library cues/evidence are present."""
    t = norm_text(text)
    if has_environmental_measurement(t) or mentions_material_quantity(t):
        return False
    explicit_environment = re.search(
        r"phát thải|khí nhà kính|co2|carbon|nước thải|chất thải|rác thải|"
        r"tái chế|tái sử dụng|đa dạng sinh học|bảo tồn|tiết kiệm (?:điện|năng lượng)|"
        r"xử lý nước|ô nhiễm|môi trường", t)
    return bool(BUSINESS_RE.search(t) and not explicit_environment)


def social_work_environment_only(text):
    """Exclude the ordinary-language use of 'work environment' absent GRI library cues."""
    t = norm_text(text)
    if not SOCIAL_WORK_RE.search(t):
        return False
    return not any(topic_supported(t, f"GRI 30{i}") for i in range(1, 9))


def library_evidence_gate(text, code, library_cards=None):
    """Validate code/library/evidence alignment without inventing code-specific rules.

    The LLM candidate assessment compares the target against the card's definition,
    reporting requirements and anti-confusion notes. This deterministic layer only
    checks that the code is defined and that target text contains a library inclusion cue.
    """
    cards = _cards(library_cards)
    card = cards.get(code)
    if not card:
        return False, "mã không tồn tại trong taxonomy/library runtime"
    missing_fields = [name for name in ("description", "reporting_requirements", "inclusion_cues")
                      if not card.get(name)]
    if missing_fields:
        return False, "thẻ thư viện thiếu trường chuẩn: " + ", ".join(missing_fields)
    matched = [cue for cue in card.get("inclusion_cues", []) if _cue_matches(text, cue)]
    if not matched:
        return False, "target thiếu cue đưa vào phù hợp với thư viện; đối chiếu định nghĩa và yêu cầu báo cáo"
    return True, "có cue thư viện; assessment phải đối chiếu đầy đủ định nghĩa, yêu cầu báo cáo và lưu ý chống nhầm"


# Compatibility alias for callers outside this package. The function is a cue
# alignment gate; the LLM assessment remains responsible for evaluating all
# reporting requirements from the canonical card.
disclosure_requirements_met = library_evidence_gate
