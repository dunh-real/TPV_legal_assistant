import re
from typing import Optional

from src.models.schemas import MechanicalFinding
from src.services.format_checker import DocBlock
from src.services.rule_loader import RuleLoader

THUA_DAU_CACH_RE = re.compile(r"(?<=\S)[ \t]{2,}(?=\S)")
CACH_TRUOC_DAU_CAU_RE = re.compile(r"[ \t]+(?=[,;:\!\?]|\.(?!\.\.))")
THIEU_CACH_SAU_DAU_CAU_RE = re.compile(r"([,;])([A-Za-zÀ-ỹĐđ])")
LAP_TU_RE = re.compile(r"\b([A-Za-zÀ-ỹĐđ]{2,})\s+\1\b", re.IGNORECASE)
PAREN_RE = re.compile(r"[()]")
NUMBERING_PAREN_PREFIX_RE = re.compile(r"(?:^|\n|\s)(?:[a-zđ]|\d{1,3})$", re.IGNORECASE)
PLACEHOLDER_INLINE_PATTERNS = [
    (re.compile(r"\{\{[^}\n]+\}\}"), "Biến mẫu {{...}} chưa được điền giá trị thực tế."),
    (re.compile(r"\[(?:điền|nhập|ghi|tên|ngày|số|chức vụ|địa chỉ|đơn vị|\.\.\.)[^\]]{0,40}\]", re.IGNORECASE), "Khung gợi ý [...] chưa điền."),
    (re.compile(r"\.{4,}|_{4,}|…{2,}"), "Chỗ trống dấu chấm/gạch dưới chưa điền thông tin."),
    (re.compile(r"\bXXX+\b"), "Ký hiệu giữ chỗ XXX chưa thay thế."),
]


class MechanicalSpellChecker:
    """
    Thực thi Rule Cơ học mặt chữ theo cấu hình mục 'co_hoc' trong config/rules/chinh_ta.yaml:
    - Bỏ qua toàn bộ khối bảng (block.kind == "table").
    - Trả về vị trí chính xác (start, end) để khoanh vùng trực tiếp trên văn bản.
    """

    def __init__(self, rule_loader: Optional[RuleLoader] = None):
        self.rule_loader = rule_loader or RuleLoader()

    @staticmethod
    def build_non_table_text(blocks: list[DocBlock]) -> str:
        """Ghép các đoạn không phải bảng thành chuỗi văn bản thống nhất để kiểm tra cơ học & LLM."""
        return "\n".join(b.text for b in blocks if b.kind != "table")

    def check_text(self, text: str) -> list[MechanicalFinding]:
        if not text:
            return []

        cfg = self.rule_loader.load_chinh_ta_rules().get("co_hoc", {})
        rules = cfg.get("rules", {})
        findings: list[MechanicalFinding] = []

        # 1. thua_dau_cach
        r1 = rules.get("thua_dau_cach", {})
        if r1.get("enabled", True):
            for m in THUA_DAU_CACH_RE.finditer(text):
                findings.append(
                    MechanicalFinding(
                        rule_code="thua_dau_cach",
                        type="spacing",
                        severity=r1.get("severity", "warning"),
                        start=m.start(),
                        end=m.end(),
                        excerpt=text[max(0, m.start() - 12) : min(len(text), m.end() + 12)],
                        suggest=str(r1.get("suggest", " ")),
                        message="Thừa khoảng trắng/tab liên tiếp giữa các từ.",
                    )
                )

        # 2. cach_truoc_dau_cau
        r2 = rules.get("cach_truoc_dau_cau", {})
        if r2.get("enabled", True):
            for m in CACH_TRUOC_DAU_CAU_RE.finditer(text):
                findings.append(
                    MechanicalFinding(
                        rule_code="cach_truoc_dau_cau",
                        type="punctuation",
                        severity=r2.get("severity", "warning"),
                        start=m.start(),
                        end=m.end(),
                        excerpt=text[max(0, m.start() - 10) : min(len(text), m.end() + 10)],
                        suggest="",
                        message="Có khoảng trắng thừa đứng ngay trước dấu câu.",
                    )
                )

        # 3. thieu_cach_sau_dau_cau
        r3 = rules.get("thieu_cach_sau_dau_cau", {})
        if r3.get("enabled", True):
            for m in THIEU_CACH_SAU_DAU_CAU_RE.finditer(text):
                dau = m.group(1)
                findings.append(
                    MechanicalFinding(
                        rule_code="thieu_cach_sau_dau_cau",
                        type="punctuation",
                        severity=r3.get("severity", "warning"),
                        start=m.start(),
                        end=m.end(),
                        excerpt=text[max(0, m.start() - 10) : min(len(text), m.end() + 12)],
                        suggest=f"{dau} {m.group(2)}",
                        message=f"Thiếu khoảng trắng sau dấu '{dau}'.",
                    )
                )

        # 4. lap_tu (bỏ qua danh sách từ láy cho phép)
        r4 = rules.get("lap_tu", {})
        if r4.get("enabled", True):
            whitelist = {w.strip().lower() for w in r4.get("cho_phep", [])}
            for m in LAP_TU_RE.finditer(text):
                word = m.group(1)
                if word.lower() in whitelist:
                    continue
                findings.append(
                    MechanicalFinding(
                        rule_code="lap_tu",
                        type="duplicate",
                        severity=r4.get("severity", "warning"),
                        start=m.start(),
                        end=m.end(),
                        excerpt=m.group(0),
                        suggest=word,
                        message=f"Lặp từ '{word}' 2 lần liên tiếp.",
                    )
                )

        # 5. ngoac_khong_dong (loại trừ đánh số a), b), 12))
        r5 = rules.get("ngoac_khong_dong", {})
        if r5.get("enabled", True):
            stack: list[int] = []
            for m in PAREN_RE.finditer(text):
                ch = m.group(0)
                pos = m.start()
                if ch == "(":
                    stack.append(pos)
                else:
                    # Bỏ qua ký hiệu đánh số thứ tự như a), b), 12) trước khi ghép cặp ngoặc
                    before = text[max(0, pos - 6) : pos]
                    if NUMBERING_PAREN_PREFIX_RE.search(before):
                        continue
                    if stack:
                        stack.pop()
                    else:
                        findings.append(
                            MechanicalFinding(
                                rule_code="ngoac_khong_dong",
                                type="punctuation",
                                severity=r5.get("severity", "warning"),
                                start=pos,
                                end=pos + 1,
                                excerpt=text[max(0, pos - 12) : min(len(text), pos + 12)],
                                suggest="",
                                message="Dấu ngoặc đóng ')' dư thừa (chưa có '(' mở tương ứng).",
                            )
                        )
            for open_pos in stack:
                findings.append(
                    MechanicalFinding(
                        rule_code="ngoac_khong_dong",
                        type="punctuation",
                        severity=r5.get("severity", "warning"),
                        start=open_pos,
                        end=open_pos + 1,
                        excerpt=text[max(0, open_pos - 12) : min(len(text), open_pos + 15)],
                        suggest=")",
                        message="Dấu ngoặc mở '(' chưa được đóng.",
                    )
                )

        # 6. placeholder_chua_dien
        r6 = rules.get("placeholder_chua_dien", {})
        if r6.get("enabled", True):
            for pat, msg in PLACEHOLDER_INLINE_PATTERNS:
                for m in pat.finditer(text):
                    findings.append(
                        MechanicalFinding(
                            rule_code="placeholder_chua_dien",
                            type="placeholder",
                            severity=r6.get("severity", "warning"),
                            start=m.start(),
                            end=m.end(),
                            excerpt=text[max(0, m.start() - 12) : min(len(text), m.end() + 12)],
                            suggest="",
                            message=msg,
                        )
                    )

        findings.sort(key=lambda f: f.start)
        return findings
