"""Checklist expert-style cho các dòng Gold Audit còn UNCERTAIN.

Đây là policy review có thể tái lập, không giả mạo chữ ký con người. Mỗi quyết
định dựa trên target; context chỉ giúp nhận diện mảnh bảng và không thay evidence.
"""
import argparse
import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from vigri.common import ROOT
from vigri.gold_audit import read_queue, validate_adjudications


def fold(text):
    text = unicodedata.normalize("NFD", (text or "").lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    text = re.sub(r"\b(m|co|ch|n)\s+([234])\b", r"\1\2", text)
    return re.sub(r"\s+", " ", text.replace("đ", "d")).strip()


NUMBER = re.compile(r"(?<![a-z])\d[\d.,]*")  # không coi 3 trong m3 hoặc 2 trong CO2 là số liệu
MASS_VOLUME = re.compile(r"(?<![a-z])(?:tan(?!\s+dung)|kg|m\s*3|m³|lit|l|ml|megalit|nm\s*3|mmbtu)(?![a-z])")
ENERGY_UNIT = re.compile(r"(?<![a-z])(?:kw|kwh|kw\.h|mwh|gwh)(?:a)?(?![a-z])|(?<![a-z])(?:gj|mj|tj|kj|mmbtu|toe|lit|kg|nm\s*3)(?![a-z])")
STRONG_ENERGY_UNIT = re.compile(r"(?<![a-z])(?:kw|kwh|kw\.h|mwh|gwh)(?:a)?(?![a-z])|(?<![a-z])(?:gj|mj|tj|kj|mmbtu|toe)(?![a-z])")
WATER_UNIT = re.compile(r"(?<![a-z])(?:m\s*3|m³|lit|ml|megalit)(?![a-z])")
GHG_UNIT = re.compile(r"(?:t\s*co2(?:e|[- ]?eq)?|kg\s*co2(?:e|[- ]?eq)?|tan\s*co2(?:e|\s*td)?|co2\s*td|co2e)")
FUTURE = re.compile(r"ke hoach|lo trinh|muc tieu|du kien|se |huong toi|phan dau")
ACTUAL = re.compile(r"da |thuc hien|trien khai|lap dat|su dung|van hanh|dat |giam duoc|tiet kiem duoc|ky ket")


def has(text, pattern):
    return bool(re.search(pattern, text))


def qty(text, unit=None):
    return bool(NUMBER.search(text) and (unit is None or unit.search(text)))


def data_numbers(text):
    """Các số liệu thực, loại năm dương lịch và số hiệu GRI/Scope."""
    values = []
    for match in NUMBER.finditer(text):
        token = match.group(0).strip(".,")
        if re.fullmatch(r"(?:19|20)\d{2}", token):
            continue
        prefix = text[max(0, match.start() - 10):match.start()]
        if re.search(r"(?:gri|scope|pham vi)\s*$", prefix):
            continue
        values.append(token)
    return values


def result(decision, reason, confidence="MEDIUM"):
    return decision, confidence, reason


def expert_decide(row):
    code = row["gri_code"]
    t = fold(row.get("target_text", ""))
    future_only = bool(FUTURE.search(t) and not ACTUAL.search(t))

    if code == "GRI 301-1":
        material = has(t, r"nguyen (?:vat )?lieu|vat lieu|bao bi|mia|malt|dau nanh|tom|go|nhua|giay|soi|bong|vai|thep|quang|sua|hoa chat|khi \(nguyen lieu\)")
        return result("ACCEPT", "Có loại nguyên vật liệu và lượng theo khối lượng/thể tích") if material and qty(t, MASS_VOLUME) else result("REJECT", "Không có lượng nguyên vật liệu đầu vào trong target")

    if code == "GRI 301-2":
        wrong = has(t, r"quy bao ve moi truong|dong gop tai chinh|chat thai.*tai che|ban phe lieu|chuyen giao.*tai che")
        recycled_input = has(t, r"nguyen (?:vat )?lieu tai che|vat lieu tai che|soi tai che|hat nhua.*tai che|tai che.*dau vao")
        planned = bool(FUTURE.search(t) and not has(t, r"da dat|hien dat|ket qua.*dat"))
        if wrong or planned:
            return result("REJECT", "EPR/kế hoạch hoặc tái chế chất thải đầu ra, không phải đầu vào tái chế")
        quantified_input = bool(data_numbers(t)) and ("%" in t or bool(MASS_VOLUME.search(t)))
        return result("ACCEPT", "Có nguyên liệu đầu vào tái chế và lượng/tỷ lệ thực tế") if recycled_input and quantified_input else result("REJECT", "Thiếu lượng/tỷ lệ nguyên liệu đầu vào tái chế thực tế")

    if code == "GRI 301-3":
        reclaimed = has(t, r"thu hoi.*(?:san pham|bao bi)|(?:san pham|bao bi).*thu hoi|hoan tra.*(?:san pham|bao bi)|take.?back")
        if future_only or has(t, r"ke hoach tai che|trach nhiem mo rong|\bepr\b") and not qty(t):
            return result("REJECT", "Chỉ là kế hoạch/EPR, chưa có sản phẩm hoặc bao bì được thu hồi")
        quantified_reclaim = bool(data_numbers(t)) and ("%" in t or bool(MASS_VOLUME.search(t)))
        return result("ACCEPT", "Có tỷ lệ/lượng sản phẩm hoặc bao bì thu hồi") if reclaimed and quantified_reclaim else result("REJECT", "Tái chế/EPR không tự chứng minh sản phẩm/bao bì đã được thu hồi")

    if code == "GRI 302-1":
        energy = has(t, r"dien|nang luong|nhien lieu|dau do|xang|than|gas|khi \(nhien lieu\)|hoi nuoc|mmbtu") or bool(STRONG_ENERGY_UNIT.search(t))
        consumption = (has(t, r"tieu thu|su dung|mua tu|nhien lieu|dau do|xang|than|gas|khi \(nhien lieu\)|bang tong hop nang luong")
                       or (len(t) < 80 and has(t, r"dien|dau do|xang|than|gas")))
        measured_energy = qty(t, ENERGY_UNIT) and has(t, r"kwh|kw\.h|mwh|gwh|gj|mj|tj|mmbtu|dien|gas|nhien lieu|dau do")
        generated_only = has(t, r"san luong|cong suat|producing|phat dien") and not has(t, r"tu dung|tieu thu|used")
        if future_only or generated_only:
            return result("REJECT", "Kế hoạch/công suất/sản lượng điện không phải năng lượng tiêu thụ")
        composition = has(t, r"nang luong tieu thu") and qty(t) and "%" in t
        fuel_mass = has(t, r"nhien lieu|trau|sinh khoi|gas|than") and consumption and qty(t, MASS_VOLUME)
        return result("ACCEPT", "Có năng lượng tiêu thụ thực tế kèm số lượng và đơn vị") if ((energy and qty(t, ENERGY_UNIT) and (consumption or measured_energy)) or composition or fuel_mass) else result("REJECT", "Thiếu lượng năng lượng tiêu thụ thực tế trong target")

    if code == "GRI 302-3":
        ratio = has(t, r"cuong do|chi so hieu suat nang luong|energy intensity|\beii\b|/\s*(?:kg|tan|san pham|ty|doanh thu)|tren (?:kg|tan|don vi|san pham|doanh thu)|moi (?:kg|tan|san pham)|tan hoi/tan mia|so voi luong mia")
        return result("ACCEPT", "Có chỉ số cường độ hoặc tỷ số năng lượng trên mẫu số") if ratio and qty(t) else result("REJECT", "Không có tỷ số cường độ năng lượng và mẫu số phù hợp")

    if code == "GRI 302-4":
        reduction = has(t, r"tiet kiem|saving|decreased|cat giam|giam.*(?:dien|nang luong|nhien lieu|hoi)|hieu qua nang luong|bien tan|den (?:led|tiet kiem)|chieu sang.*led|toi uu.*nang luong|chuyen doi.*xe nang")
        if future_only:
            return result("REJECT", "Chỉ là mục tiêu/kế hoạch giảm năng lượng")
        return result("ACCEPT", "Có biện pháp đã triển khai hoặc kết quả giảm năng lượng") if reduction and (ACTUAL.search(t) or qty(t)) else result("REJECT", "Không có biện pháp/kết quả giảm năng lượng đã thực hiện")

    if code == "GRI 303-1":
        approach = has(t, r"quan ly|theo doi|dinh muc|tuan hoan|tai su dung|tai che|thu hoi|tiet kiem|giam.*nuoc|nguon nuoc|tac dong|anh huong|o nhiem|khai thac|thu gom nuoc mua|\bcip\b")
        pure_amount = qty(t, WATER_UNIT) and not approach
        return result("ACCEPT", "Có cách tiếp cận/tương tác/quản lý nước như tài nguyên chung") if "nuoc" in t and approach and not pure_amount else result("REJECT", "Chỉ nêu rủi ro/lượng nước, chưa có cách tiếp cận tương tác với nước")

    if code == "GRI 303-2":
        water = has(t, r"nuoc thai|nuoc xa|xa thai|nuoc sau xu ly|thoat nuoc")
        management = has(t, r"xu ly|xu li|quy chuan|\bqcvn\b|tieu chuan|chat luong|kiem soat|thu gom|quan trac|cong thoat|quan ly|quan li|giam sat|\bdat\b|dat yeu cau|dat quy dinh|giay phep|giam thieu|han che|tach rieng|rieng biet|dau noi|phuong phap")
        return result("ACCEPT", "Có quản lý/xử lý/chất lượng nước thải trước khi xả") if water and management else result("REJECT", "Không có hành động quản lý tác động liên quan xả nước")

    if code == "GRI 303-3":
        withdrawal = has(t, r"khai thac|thu ve|lay tu|nguon nuoc|nuoc ngam|nuoc mat|nuoc bien|nuoc thuy cuc|withdraw|nѭ.*lҩy tӯ")
        consumption_only = has(t, r"tong luong nuoc tieu thu|nuoc tieu thu|su dung nuoc") and not withdrawal
        return result("ACCEPT", "Có lượng nước đầu vào/khai thác theo nguồn") if withdrawal and qty(t, WATER_UNIT) else result("REJECT", "Lượng tiêu thụ hoặc mảnh số không chứng minh lượng nước đầu vào theo nguồn")

    if code == "GRI 303-4":
        discharge = has(t, r"nuoc thai|nuoc xa|xa nuoc|luong nt")
        return result("ACCEPT", "Có lượng nước thải/xả nước thực tế") if discharge and qty(t, WATER_UNIT) else result("REJECT", "Thiếu lượng nước thải/xả thực tế trong target")

    if code == "GRI 303-5":
        consumed = has(t, r"nuoc.*tieu thu|tieu thu.*nuoc|nuoc.*su dung|su dung.*nuoc")
        return result("ACCEPT", "Có lượng nước tiêu thụ/sử dụng thực tế") if consumed and qty(t, WATER_UNIT) else result("REJECT", "Mảnh số/tiêu đề không tự chứng minh lượng nước tiêu thụ")

    if code == "GRI 304-2":
        biodiversity = has(t, r"da dang sinh hoc|he sinh thai|sinh canh|canh quan|dong vat|thuc vat|pha rung|rung ngap man|san ho")
        concrete = has(t, r"tac dong|anh huong|pha huy|suy giam|lan chiem|khong lan chiem|pha rung|mat noi cu tru|chuyen doi dat|vung dem|xen canh|luan canh|bao ve (?:dong vat|he sinh thai|thien dich)|khong duoc phep san bat|phuc hoi")
        generic = has(t, r"bao ve da dang sinh hoc") and not concrete
        return result("ACCEPT", "Có tác động hoặc biện pháp cụ thể đối với hệ sinh thái/đa dạng sinh học") if biodiversity and concrete and not generic else result("REJECT", "Chỉ nêu cam kết chung hoặc chưa mô tả tác động/biện pháp cụ thể tới đa dạng sinh học")

    if code in {"GRI 305-1", "GRI 305-2", "GRI 305-3"}:
        scope = code[-1]
        markers = {
            "1": r"scope\s*1|pham vi\s*1|phat thai truc tiep",
            "2": r"scope\s*2|pham vi\s*2|phat thai gian tiep.*(?:nang luong|dien)",
            "3": r"scope\s*3|pham vi\s*3|phat thai gian tiep khac|chuoi gia tri",
        }
        correct_scope = has(t, markers[scope])
        quantified = bool(data_numbers(t)) and (GHG_UNIT.search(t) or has(t, r"tco2|tan co2|kg co2"))
        questionnaire = "?" in t and has(t, r"cong ty co|co su dung cac chi so|khong\?")
        reduction_only = has(t, r"muc tieu giam|huong toi|giam \d|giam thanh cong|giam phat thai") and not quantified
        if has(t, r"khong ap dung|kiem ke|danh gia") and not quantified:
            return result("REJECT", "Chỉ nêu kiểm kê/đánh giá/không áp dụng, chưa công bố lượng phát thải")
        if questionnaire:
            return result("REJECT", "Câu hỏi/checklist quản trị không phải số liệu phát thải")
        if future_only or reduction_only:
            return result("REJECT", f"Mục tiêu/kết quả giảm không thay thế lượng phát thải gộp Scope {scope}")
        return result("ACCEPT", f"Có số liệu phát thải đúng Scope {scope}") if correct_scope and quantified else result("REJECT", f"Thiếu phạm vi Scope {scope} hoặc lượng CO2e trong target")

    if code == "GRI 305-5":
        reduction = has(t, r"giam|cat giam|tranh phat thai|trung hoa carbon|carbon neutral")
        realized = ACTUAL.search(t) or has(t, r"dat trung hoa|duoc chung nhan")
        if future_only:
            return result("REJECT", "Chỉ là mục tiêu/kế hoạch giảm phát thải")
        return result("ACCEPT", "Có kết quả giảm phát thải hoặc trung hòa carbon đã đạt") if reduction and realized and (qty(t) or has(t, r"trung hoa carbon|carbon neutral")) else result("REJECT", "Thiếu kết quả giảm phát thải đã đạt")

    if code == "GRI 306-1":
        waste = has(t, r"chat thai|rac|phe lieu|bun|tro|xi|phu pham")
        source_impact = has(t, r"phat sinh|nguon phat sinh|tac dong|anh huong|nguy co|o nhiem|chu yeu la")
        return result("ACCEPT", "Có nguồn phát sinh hoặc tác động liên quan chất thải") if waste and source_impact else result("REJECT", "Chỉ nêu xử lý/tận dụng, chưa mô tả nguồn và tác động chất thải")

    if code == "GRI 306-2":
        waste = has(t, r"chat thai|\bctnh\b|rac|phe lieu|phe pham|phu pham|bao bi|bun|tro|xi|bot da thai")
        management = has(t, r"phan loai|thu gom|xu ly|xu li|quan ly|quan li|giam thieu|han che|ngan ngua|tai su dung|tai che|tan dung|chuyen giao|luu giu|luu tru|dan nhan|so chu nguon thai|dang ky|kho chua|ban giao")
        return result("ACCEPT", "Có hành động quản lý tác động liên quan chất thải") if waste and management else result("REJECT", "Không có hành động quản lý chất thải cụ thể")

    if code == "GRI 306-3":
        waste = has(t, r"chat thai|rac|phe lieu|phe pham|bun|tro|xi")
        generated = has(t, r"phat sinh|tong|khoi luong|thu gom|chuyen giao")
        waste_table = waste and qty(t, MASS_VOLUME) and has(t, r"nam 20\d\d|chat thai (?:thong thuong|nguy hai)")
        hypothetical_reduction = has(t, r"uoc tinh neu|neu ap dung|co the.*(?:giam|tiet giam)|du kien")
        return result("ACCEPT", "Có lượng chất thải phát sinh/được thu gom trong kỳ") if waste and qty(t, MASS_VOLUME) and (generated or waste_table) and not hypothetical_reduction else result("REJECT", "Thiếu lượng chất thải thực tế phát sinh/thu gom trong target")

    if code == "GRI 306-4":
        waste = has(t, r"chat thai|rac|phe lieu|phe pham|bun|tro|xi|ba bun")
        diverted = has(t, r"tai su dung|tai che|thu hoi|chuyen huong|lam nguyen lieu|thanh vat lieu|xu ly thanh|san xuat tu|phan bon|biochar")
        if future_only:
            return result("REJECT", "Chỉ là dự án/kế hoạch chuyển hướng chất thải")
        return result("ACCEPT", "Có chất thải thực tế được tái chế/tái sử dụng/chuyển hướng") if waste and diverted and (ACTUAL.search(t) or qty(t)) else result("REJECT", "Không chứng minh chất thải đã được chuyển khỏi thải bỏ")

    if code == "GRI 306-5":
        waste = has(t, r"chat thai|\bctnh\b|dau thai|rac|phe lieu|bun|tro|xi")
        disposal = has(t, r"chon lap|thieu dot|tieu huy|thai bo|ban giao.*xu ly|phuong phap xu ly")
        return result("ACCEPT", "Có chất thải và phương thức đưa tới thải bỏ") if waste and disposal and (qty(t) or has(t, r"phuong phap xu ly|100%")) else result("REJECT", "Thiếu lượng/tỷ lệ hoặc phương thức thải bỏ cụ thể")

    if code == "GRI 307-1":
        compliance = has(t, r"moi truong|chat thai|nuoc thai") and has(t, r"vi pham|xu phat|tien phat|che tai|khieu nai")
        return result("ACCEPT", "Có kết quả tuân thủ/không vi phạm môi trường") if compliance else result("REJECT", "Không có kết quả không tuân thủ môi trường")

    if code == "GRI 308-1":
        supplier = has(t, r"nha cung cap|nha cung ung|supplier")
        screening = has(t, r"sang loc|danh gia|lua chon|tham dinh")
        environmental = has(t, r"moi truong|\besg\b|xanh")
        return result("ACCEPT", "Có sàng lọc/đánh giá nhà cung cấp theo tiêu chí môi trường") if supplier and screening and environmental else result("REJECT", "Chỉ nêu quy tắc/tuân thủ chuỗi cung ứng, chưa sàng lọc nhà cung cấp")

    return result("UNCERTAIN", "Chưa có checklist cho mã")


def write_rows(path, rows):
    fields = list(rows[0]) if rows else []
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Expert-style checklist review cho UNCERTAIN Gold Audit")
    parser.add_argument("--input", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_AI_REVIEW.csv"))
    parser.add_argument("--output", default=str(ROOT / "data" / "qa" / "GOLD_AUDIT_EXPERT_REVIEW.csv"))
    parser.add_argument("--report", default=str(ROOT / "reports" / "gold_audit_expert_policy.json"))
    args = parser.parse_args()
    rows = read_queue(args.input)
    output, changes = [], Counter()
    for original in rows:
        row = dict(original)
        if row["adjudication"] == "UNCERTAIN":
            decision, confidence, reason = expert_decide(row)
            row["adjudication"] = decision
            row["reviewer"] = "CODEX_EXPERT_CHECKLIST_V1"
            row["review_note"] = reason
            row["review_method"] = "disclosure_specific_expert_checklist"
            row["review_confidence"] = confidence
            row["review_reason_code"] = "MATCH" if decision == "ACCEPT" else "INSUFFICIENT"
            changes[(row["gri_code"], decision)] += 1
        output.append(row)
    validate_adjudications(output)
    write_rows(args.output, output)
    report = {
        "policy": "expert_style_checklist_target_evidence_only_not_human_signature",
        "input_uncertain": sum(r["adjudication"] == "UNCERTAIN" for r in rows),
        "final_decisions": dict(Counter(r["adjudication"] for r in output)),
        "reviewed_by_code": {code: dict(Counter({d: n for (c, d), n in changes.items() if c == code}))
                             for code in sorted({c for c, _ in changes})},
        "output": str(Path(args.output).resolve()),
    }
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
