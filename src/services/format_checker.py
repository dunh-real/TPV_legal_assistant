import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from src.models.schemas import CorporateStyleProfile, FormatAuditReport, FormatIssue
from src.services.rule_loader import RuleLoader

HEADING_NUMBER_PREFIX_RE = re.compile(
    r"^(?:CHƯƠNG|PHẦN|MỤC|ĐIỀU)\s+[\dIVXLCDM]+[a-zđ]?[\.:]?\s*|^\d+(?:\.\d+)*[\.:]?\s+|^[IVXLCDM]+\.\s+",
    re.IGNORECASE,
)
MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
MANUAL_HEADING_RE = re.compile(
    r"^(?:(?:CHƯƠNG|PHẦN|MỤC|ĐIỀU)\s+[\dIVXLCDM]+[a-zđ]?[\.:]?\s*.*|\d+(?:\.\d+){1,3}[\.:]?\s+\S.*|[IVXLCDM]+\.\s+\S.*)$",
    re.IGNORECASE,
)


@dataclass
class DocBlock:
    kind: str  # "heading" | "paragraph" | "table"
    text: str
    heading_level: Optional[int] = None  # Chỉ có khi khai báo qua Style Heading hoặc Markdown #
    is_bold: bool = False
    font: Optional[str] = None
    size_pt: Optional[float] = None
    alignment: Optional[str] = None
    line_spacing: Optional[float] = None
    space_after_pt: Optional[float] = None
    first_line_indent_mm: Optional[float] = None


class RuleEngine:
    """
    Thực thi nhóm Rule Cấu trúc & Trình bày theo cấu hình trong config/rules/chung.yaml.
    Áp dụng nguyên tắc 'nhất quán với chính nó' (self-consistency) cho mọi loại tài liệu.
    """

    def __init__(self, rule_loader: Optional[RuleLoader] = None):
        self.rule_loader = rule_loader or RuleLoader()

    @staticmethod
    def _normalize_font_name(name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        return re.sub(r"\s+", " ", name.strip()).lower()

    @staticmethod
    def _emu_to_mm(emu_val: Optional[int]) -> Optional[float]:
        if emu_val is None:
            return None
        return round(float(emu_val) / 36000.0, 2)

    def _extract_docx_blocks_and_pages(
        self,
        path: Path,
        heading_max_chars: int,
    ) -> tuple[list[DocBlock], list[dict[str, Optional[float]]], int, int]:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc = Document(str(path))
        blocks: list[DocBlock] = []
        para_count = 0
        table_count = len(doc.tables)

        default_font: Optional[str] = None
        default_size_pt: Optional[float] = None
        try:
            normal = doc.styles["Normal"]
            if normal and normal.font:
                default_font = normal.font.name
                if normal.font.size:
                    default_size_pt = round(normal.font.size.pt, 1)
        except Exception:
            pass

        for child in doc.element.body:
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue
                para_count += 1

                style_name = (para.style.name or "") if para.style else ""
                m_style_h = re.match(r"Heading\s*(\d+)", style_name, re.IGNORECASE)
                heading_level = int(m_style_h.group(1)) if m_style_h else None

                is_heading = False
                if heading_level is not None:
                    is_heading = True
                elif len(text) <= heading_max_chars and MANUAL_HEADING_RE.match(text):
                    is_heading = True

                # Lấy font/size phổ biến nhất trong các run của đoạn
                run_fonts: Counter[str] = Counter()
                run_sizes: Counter[float] = Counter()
                all_bold = True
                has_nonempty_run = False

                for r in para.runs:
                    if not r.text.strip():
                        continue
                    has_nonempty_run = True
                    if not r.bold:
                        all_bold = False
                    fn = r.font.name or default_font
                    if fn:
                        run_fonts[fn] += len(r.text.strip())
                    if r.font.size is not None:
                        run_sizes[round(r.font.size.pt, 1)] += len(r.text.strip())
                    elif default_size_pt is not None:
                        run_sizes[default_size_pt] += len(r.text.strip())

                dom_font = run_fonts.most_common(1)[0][0] if run_fonts else default_font
                dom_size = run_sizes.most_common(1)[0][0] if run_sizes else default_size_pt

                align_val = str(para.alignment) if para.alignment is not None else "LEFT"
                ls_val = (
                    round(float(para.paragraph_format.line_spacing), 2)
                    if para.paragraph_format and isinstance(para.paragraph_format.line_spacing, (int, float))
                    else None
                )
                sa_val = (
                    round(float(para.paragraph_format.space_after.pt), 1)
                    if para.paragraph_format and para.paragraph_format.space_after is not None
                    else None
                )
                indent_mm = (
                    self._emu_to_mm(int(para.paragraph_format.first_line_indent))
                    if para.paragraph_format and para.paragraph_format.first_line_indent is not None
                    else 0.0
                )

                blocks.append(
                    DocBlock(
                        kind="heading" if is_heading else "paragraph",
                        text=text,
                        heading_level=heading_level,
                        is_bold=(has_nonempty_run and all_bold),
                        font=dom_font,
                        size_pt=dom_size,
                        alignment=align_val,
                        line_spacing=ls_val,
                        space_after_pt=sa_val,
                        first_line_indent_mm=indent_mm,
                    )
                )
            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows_txt = [
                    " | ".join(c.text.replace("\n", " ").strip() for c in row.cells)
                    for row in table.rows
                ]
                blocks.append(DocBlock(kind="table", text="\n".join(rows_txt)))

        pages_info: list[dict[str, Optional[float]]] = []
        for sec in doc.sections:
            pages_info.append(
                {
                    "width_mm": self._emu_to_mm(sec.page_width),
                    "height_mm": self._emu_to_mm(sec.page_height),
                    "top_mm": self._emu_to_mm(sec.top_margin),
                    "bottom_mm": self._emu_to_mm(sec.bottom_margin),
                    "left_mm": self._emu_to_mm(sec.left_margin),
                    "right_mm": self._emu_to_mm(sec.right_margin),
                }
            )

        return blocks, pages_info, para_count, table_count

    @staticmethod
    def _extract_plain_blocks(path: Path, heading_max_chars: int) -> tuple[list[DocBlock], bool]:
        ext = path.suffix.lower()
        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            raw = "\n".join(p.extract_text() or "" for p in reader.pages)
        else:
            raw = path.read_text(encoding="utf-8-sig")

        blocks: list[DocBlock] = []
        for line in raw.replace("\r\n", "\n").splitlines():
            s = line.strip()
            if not s:
                continue
            m_md = MARKDOWN_HEADING_RE.match(s)
            if m_md:
                blocks.append(
                    DocBlock(
                        kind="heading",
                        text=m_md.group(2).strip(),
                        heading_level=len(m_md.group(1)),
                    )
                )
            elif len(s) <= heading_max_chars and MANUAL_HEADING_RE.match(s):
                blocks.append(DocBlock(kind="heading", text=s, heading_level=None))
            else:
                blocks.append(DocBlock(kind="paragraph", text=s))

        # .txt / .md không có thông tin định dạng font/lề
        return blocks, False

    def audit_file(
        self,
        file_path: str | Path,
        profile: Optional[CorporateStyleProfile] = None,
    ) -> FormatAuditReport:
        chung_cfg = self.rule_loader.load_chung_rules()
        struct_cfg = chung_cfg.get("structure", {})
        cons_cfg = chung_cfg.get("consistency", {})
        page_cfg = chung_cfg.get("page", {})
        admin_cfg = chung_cfg.get("administrative", {})

        heading_max_chars = int(struct_cfg.get("heading_max_chars", 100))
        path = Path(file_path)
        ext = path.suffix.lower()

        pages_info: list[dict[str, Optional[float]]] = []
        para_count = 0
        table_count = 0

        if ext == ".docx":
            blocks, pages_info, para_count, table_count = self._extract_docx_blocks_and_pages(path, heading_max_chars)
            has_format_info = True
        else:
            blocks, has_format_info = self._extract_plain_blocks(path, heading_max_chars)
            para_count = len([b for b in blocks if b.kind != "table"])

        issues: list[FormatIssue] = []
        skipped_groups: list[dict[str, str]] = []

        # 1. Nhóm Structure & Nhóm Thể thức Hành chính (administrative)
        issues.extend(self._check_structure(blocks, struct_cfg))
        issues.extend(self._check_administrative(blocks, admin_cfg, profile))

        # 2. Nhóm Consistency & Page (chỉ chạy khi has_format_info == True)
        detected_fonts: list[str] = []
        if has_format_info:
            cons_issues, detected_fonts = self._check_consistency(blocks, cons_cfg)
            issues.extend(cons_issues)
            issues.extend(self._check_page(pages_info, page_cfg))
        else:
            reason = f"Tệp định dạng '{ext}' không chứa thông tin định dạng (phông chữ, cỡ chữ, lề trang)."
            skipped_groups.append({"group": "consistency.*", "status": "skipped", "reason": reason})
            skipped_groups.append({"group": "page.*", "status": "skipped", "reason": reason})

        # Tính điểm từ severity
        penalty = 0
        for iss in issues:
            penalty += 8 if iss.severity in {"warning", "HIGH", "MEDIUM"} else 3
        score = max(0, min(100, 100 - penalty))

        profile_name = profile.name if profile else "RuleEngine (chung.yaml - Nhất quán với chính nó)"
        return FormatAuditReport(
            score=score,
            profile_used=profile_name,
            has_format_info=has_format_info,
            total_paragraphs=para_count,
            total_tables=table_count,
            detected_fonts=detected_fonts,
            skipped_groups=skipped_groups,
            issues=issues,
        )

    def _check_structure(self, blocks: list[DocBlock], struct_cfg: dict[str, Any]) -> list[FormatIssue]:
        rules = struct_cfg.get("rules", {})
        issues: list[FormatIssue] = []
        if not blocks:
            return issues

        # structure.title: Tài liệu phải mở đầu bằng một tiêu đề (tối đa max_chars: 150)
        title_rule = rules.get("title", {})
        if title_rule.get("enabled", True):
            max_title_chars = int(title_rule.get("max_chars", 150))
            first = blocks[0]
            if first.kind == "table" or len(first.text) > max_title_chars:
                issues.append(
                    FormatIssue(
                        rule_code="structure.title",
                        category="structure",
                        severity=title_rule.get("severity", "warning"),
                        location="Đầu tài liệu",
                        message=f"Tài liệu nên mở đầu bằng tiêu đề ngắn gọn (tối đa {max_title_chars} ký tự).",
                        suggestion="Đặt tiêu đề văn bản ở dòng đầu tiên.",
                    )
                )

        # structure.heading_levels: Chỉ chạy khi khai báo cấp bằng Style/Markdown
        hl_rule = rules.get("heading_levels", {})
        if hl_rule.get("enabled", True):
            styled_headings = [(idx, b) for idx, b in enumerate(blocks) if b.kind == "heading" and b.heading_level is not None]
            for i in range(1, len(styled_headings)):
                prev_lvl = styled_headings[i - 1][1].heading_level or 1
                curr_lvl = styled_headings[i][1].heading_level or 1
                if curr_lvl - prev_lvl > 1:
                    issues.append(
                        FormatIssue(
                            rule_code="structure.heading_levels",
                            category="structure",
                            severity=hl_rule.get("severity", "warning"),
                            location=f"Mục '{styled_headings[i][1].text[:45]}'",
                            message=f"Nhảy cấp tiêu đề từ cấp {prev_lvl} xuống thẳng cấp {curr_lvl}.",
                            suggestion=f"Dùng tiêu đề cấp {prev_lvl + 1} trước khi xuống cấp {curr_lvl}.",
                        )
                    )

        # structure.empty_section: Mục không có nội dung bên dưới (trừ mục cha đứng ngay trên mục con)
        es_rule = rules.get("empty_section", {})
        if es_rule.get("enabled", True):
            for idx, b in enumerate(blocks):
                if b.kind != "heading":
                    continue
                if idx + 1 >= len(blocks):
                    issues.append(
                        FormatIssue(
                            rule_code="structure.empty_section",
                            category="structure",
                            severity=es_rule.get("severity", "warning"),
                            location=f"Mục '{b.text[:45]}'",
                            message="Mục ở cuối tài liệu nhưng không có nội dung bên dưới.",
                            suggestion="Bổ sung nội dung cho mục hoặc xóa mục trống.",
                        )
                    )
                else:
                    nxt = blocks[idx + 1]
                    if nxt.kind == "heading":
                        # Nếu là mục cha (level nhỏ hơn mục con) thì hợp lệ
                        is_parent_of_next = (
                            b.heading_level is not None
                            and nxt.heading_level is not None
                            and nxt.heading_level > b.heading_level
                        )
                        if not is_parent_of_next:
                            issues.append(
                                FormatIssue(
                                    rule_code="structure.empty_section",
                                    category="structure",
                                    severity=es_rule.get("severity", "warning"),
                                    location=f"Mục '{b.text[:45]}'",
                                    message="Mục không có nội dung bên dưới trước khi sang mục mới.",
                                    suggestion="Bổ sung nội dung cho mục này.",
                                )
                            )

        # structure.duplicate_heading: Hai mục trùng tên (sau khi bỏ số thứ tự đầu)
        dh_rule = rules.get("duplicate_heading", {})
        if dh_rule.get("enabled", True):
            seen_names: dict[str, str] = {}
            for b in blocks:
                if b.kind != "heading":
                    continue
                stripped_name = HEADING_NUMBER_PREFIX_RE.sub("", b.text).strip().lower()
                if not stripped_name:
                    continue
                if stripped_name in seen_names:
                    issues.append(
                        FormatIssue(
                            rule_code="structure.duplicate_heading",
                            category="structure",
                            severity=dh_rule.get("severity", "info"),
                            location=f"Mục '{b.text[:45]}'",
                            message=f"Tiêu đề mục bị trùng tên với mục '{seen_names[stripped_name][:45]}'.",
                            suggestion="Đặt tên tiêu đề phân biệt rõ nội dung từng mục.",
                        )
                    )
                else:
                    seen_names[stripped_name] = b.text

        # structure.paragraph_length: Đoạn văn dài > 1500 ký tự
        pl_rule = rules.get("paragraph_length", {})
        if pl_rule.get("enabled", True):
            max_p_chars = int(pl_rule.get("max_chars", 1500))
            for idx, b in enumerate(blocks, start=1):
                if b.kind == "paragraph" and len(b.text) > max_p_chars:
                    issues.append(
                        FormatIssue(
                            rule_code="structure.paragraph_length",
                            category="structure",
                            severity=pl_rule.get("severity", "info"),
                            location=f"Đoạn #{idx}: '{b.text[:40]}...'",
                            message=f"Đoạn văn dài {len(b.text)} ký tự, vượt ngưỡng {max_p_chars} ký tự.",
                            suggestion="Cân nhắc tách thành các đoạn ngắn hoặc gạch đầu dòng để dễ đọc.",
                        )
                    )

        return issues

    def _check_consistency(
        self,
        blocks: list[DocBlock],
        cons_cfg: dict[str, Any],
    ) -> tuple[list[FormatIssue], list[str]]:
        rules = cons_cfg.get("rules", {})
        default_min_chars = int(cons_cfg.get("min_chars", 40))
        min_blocks = int(cons_cfg.get("min_blocks", 4))
        min_dominance = float(cons_cfg.get("min_dominance", 0.6))
        max_findings = int(cons_cfg.get("max_findings", 5))
        bold_max_chars = int(cons_cfg.get("bold_heading_max_chars", 80))

        # _body_blocks: bỏ heading, bảng, và dòng in đậm <= 80 ký tự
        body_blocks = [
            b
            for b in blocks
            if b.kind == "paragraph" and not (b.is_bold and len(b.text) <= bold_max_chars)
        ]

        issues: list[FormatIssue] = []
        detected_fonts = sorted({b.font for b in body_blocks if b.font})

        def evaluate_categorical(
            rule_key: str,
            values_with_blocks: list[tuple[Any, DocBlock]],
            severity: str,
            label: str,
        ) -> None:
            if len(values_with_blocks) < min_blocks:
                return
            counter = Counter(v for v, _ in values_with_blocks)
            dom_val, dom_cnt = counter.most_common(1)[0]
            ratio = dom_cnt / len(values_with_blocks)
            if ratio < min_dominance:
                issues.append(
                    FormatIssue(
                        rule_code=f"consistency.{rule_key}",
                        category="consistency",
                        severity=severity,  # type: ignore[arg-type]
                        location="Toàn bộ nội dung chính",
                        message=f"{label} không thống nhất (kiểu phổ biến nhất '{dom_val}' chỉ chiếm {ratio:.0%} < {min_dominance:.0%}).",
                        suggestion=f"Đồng bộ {label.lower()} cho các đoạn nội dung chính.",
                    )
                )
                return

            deviations = [(v, blk) for v, blk in values_with_blocks if v != dom_val]
            if not deviations:
                return
            if len(deviations) > max_findings:
                issues.append(
                    FormatIssue(
                        rule_code=f"consistency.{rule_key}",
                        category="consistency",
                        severity=severity,  # type: ignore[arg-type]
                        location=f"{len(deviations)} đoạn văn",
                        message=f"Có {len(deviations)} đoạn có {label.lower()} lệch so với chuẩn chung ('{dom_val}').",
                        suggestion=f"Đồng bộ lại về '{dom_val}'.",
                    )
                )
            else:
                for val, blk in deviations:
                    issues.append(
                        FormatIssue(
                            rule_code=f"consistency.{rule_key}",
                            category="consistency",
                            severity=severity,  # type: ignore[arg-type]
                            location=f"Đoạn: '{blk.text[:45]}...'",
                            message=f"{label} là '{val}', lệch so với chuẩn chung '{dom_val}'.",
                            suggestion=f"Chuyển về '{dom_val}'.",
                        )
                    )

        def evaluate_numeric(
            rule_key: str,
            values_with_blocks: list[tuple[float, DocBlock]],
            tolerance: float,
            severity: str,
            label: str,
            unit: str = "",
        ) -> None:
            if len(values_with_blocks) < min_blocks:
                return
            counter = Counter(v for v, _ in values_with_blocks)
            dom_val, _ = counter.most_common(1)[0]
            within = sum(1 for v, _ in values_with_blocks if abs(v - dom_val) <= tolerance)
            ratio = within / len(values_with_blocks)
            if ratio < min_dominance:
                issues.append(
                    FormatIssue(
                        rule_code=f"consistency.{rule_key}",
                        category="consistency",
                        severity=severity,  # type: ignore[arg-type]
                        location="Toàn bộ nội dung chính",
                        message=f"{label} không thống nhất (mức chuẩn '{dom_val}{unit}' chỉ chiếm {ratio:.0%}).",
                        suggestion=f"Đồng bộ {label.lower()} về {dom_val}{unit}.",
                    )
                )
                return

            deviations = [(v, blk) for v, blk in values_with_blocks if abs(v - dom_val) > tolerance]
            if not deviations:
                return
            if len(deviations) > max_findings:
                issues.append(
                    FormatIssue(
                        rule_code=f"consistency.{rule_key}",
                        category="consistency",
                        severity=severity,  # type: ignore[arg-type]
                        location=f"{len(deviations)} đoạn văn",
                        message=f"Có {len(deviations)} đoạn có {label.lower()} lệch so với chuẩn chung ({dom_val}{unit}).",
                        suggestion=f"Đồng bộ lại về {dom_val}{unit}.",
                    )
                )
            else:
                for val, blk in deviations:
                    issues.append(
                        FormatIssue(
                            rule_code=f"consistency.{rule_key}",
                            category="consistency",
                            severity=severity,  # type: ignore[arg-type]
                            location=f"Đoạn: '{blk.text[:45]}...'",
                            message=f"{label} là {val}{unit}, lệch so với chuẩn chung {dom_val}{unit}.",
                            suggestion=f"Đổi về {dom_val}{unit}.",
                        )
                    )

        # consistency.font
        r_font = rules.get("font", {})
        if r_font.get("enabled", True):
            mc = int(r_font.get("min_chars", 0))
            pairs = [
                (self._normalize_font_name(b.font), b)
                for b in body_blocks
                if b.font and len(b.text) >= mc
            ]
            evaluate_categorical("font", pairs, r_font.get("severity", "warning"), "Phông chữ")

        # consistency.size_pt
        r_size = rules.get("size_pt", {})
        if r_size.get("enabled", True):
            mc = int(r_size.get("min_chars", 0))
            tol = float(r_size.get("tolerance_pt", 0.5))
            pairs_num = [(float(b.size_pt), b) for b in body_blocks if b.size_pt is not None and len(b.text) >= mc]
            evaluate_numeric("size_pt", pairs_num, tol, r_size.get("severity", "warning"), "Cỡ chữ", "pt")

        # consistency.alignment
        r_align = rules.get("alignment", {})
        if r_align.get("enabled", True):
            mc = int(r_align.get("min_chars", default_min_chars))
            pairs = [(b.alignment, b) for b in body_blocks if b.alignment and len(b.text) >= mc]
            evaluate_categorical("alignment", pairs, r_align.get("severity", "info"), "Canh lề đoạn")

        # consistency.line_spacing
        r_ls = rules.get("line_spacing", {})
        if r_ls.get("enabled", True):
            mc = int(r_ls.get("min_chars", default_min_chars))
            tol = float(r_ls.get("tolerance", 0.05))
            pairs_num = [(float(b.line_spacing), b) for b in body_blocks if b.line_spacing is not None and len(b.text) >= mc]
            evaluate_numeric("line_spacing", pairs_num, tol, r_ls.get("severity", "info"), "Giãn dòng")

        # consistency.paragraph_spacing_pt
        r_ps = rules.get("paragraph_spacing_pt", {})
        if r_ps.get("enabled", True):
            mc = int(r_ps.get("min_chars", default_min_chars))
            tol = float(r_ps.get("tolerance_pt", 0.5))
            pairs_num = [(float(b.space_after_pt), b) for b in body_blocks if b.space_after_pt is not None and len(b.text) >= mc]
            evaluate_numeric("paragraph_spacing_pt", pairs_num, tol, r_ps.get("severity", "info"), "Khoảng cách sau đoạn", "pt")

        # consistency.first_line_indent_mm
        r_ind = rules.get("first_line_indent_mm", {})
        if r_ind.get("enabled", True):
            mc = int(r_ind.get("min_chars", default_min_chars))
            tol = float(r_ind.get("tolerance_mm", 2.0))
            sev = r_ind.get("severity", "warning")
            pairs_ind = [(float(b.first_line_indent_mm or 0.0), b) for b in body_blocks if b.first_line_indent_mm is not None and len(b.text) >= mc]
            if len(pairs_ind) >= min_blocks:
                non_indented = [blk for val, blk in pairs_ind if val < 1.0]
                if r_ind.get("require_indent", True) and len(non_indented) == len(pairs_ind):
                    issues.append(
                        FormatIssue(
                            rule_code="consistency.first_line_indent_mm",
                            category="consistency",
                            severity=sev,  # type: ignore[arg-type]
                            location=f"Toàn bộ {len(pairs_ind)} đoạn nội dung chính",
                            message="Các đoạn nội dung chính đều chưa lùi đầu dòng (0mm).",
                            suggestion=f"Thụt đầu dòng (First Line Indent) khoảng {r_ind.get('min_indent_mm', 10.0)}mm - {r_ind.get('max_indent_mm', 12.7)}mm cho các đoạn văn.",
                        )
                    )
                else:
                    evaluate_numeric("first_line_indent_mm", pairs_ind, tol, sev, "Lùi đầu dòng", "mm")

        return issues, detected_fonts

    def _check_administrative(
        self,
        blocks: list[DocBlock],
        admin_cfg: dict[str, Any],
        profile: Optional[CorporateStyleProfile],
    ) -> list[FormatIssue]:
        rules = admin_cfg.get("rules", {})
        issues: list[FormatIssue] = []
        if not blocks:
            return issues

        full_text = "\n".join(b.text for b in blocks)
        lower_full = full_text.lower()
        head_text = "\n".join(b.text for b in blocks[:8]).lower()
        tail_text = "\n".join(b.text for b in blocks[-8:]).lower()

        # 1. administrative.national_header (Quốc hiệu & Tiêu ngữ)
        nh_rule = rules.get("national_header", {})
        if nh_rule.get("enabled", True):
            has_qh = "cộng hòa xã hội chủ nghĩa việt nam" in head_text or "cộng hoà xã hội chủ nghĩa việt nam" in head_text
            has_tn = "độc lập - tự do - hạnh phúc" in head_text
            if not has_qh or not has_tn:
                missing_parts = []
                if not has_qh:
                    missing_parts.append("Quốc hiệu (CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM)")
                if not has_tn:
                    missing_parts.append("Tiêu ngữ (Độc lập - Tự do - Hạnh phúc)")
                issues.append(
                    FormatIssue(
                        rule_code="administrative.national_header",
                        category="administrative",
                        severity=nh_rule.get("severity", "warning"),
                        location="Phần đầu văn bản",
                        message=f"Thiếu {' và '.join(missing_parts)}.",
                        suggestion="Bổ sung Quốc hiệu và Tiêu ngữ ở đầu văn bản nếu phát hành theo thể thức hành chính/hợp đồng chuẩn.",
                    )
                )

        # 2. administrative.date_location (Địa danh, ngày tháng năm)
        dl_rule = rules.get("date_location", {})
        if dl_rule.get("enabled", True):
            has_date = bool(
                re.search(r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}", lower_full)
                or re.search(r"ngày\s+\d{1,2}/\d{1,2}/\d{4}", lower_full)
            )
            if not has_date:
                issues.append(
                    FormatIssue(
                        rule_code="administrative.date_location",
                        category="administrative",
                        severity=dl_rule.get("severity", "info"),
                        location="Phần đầu hoặc cuối văn bản",
                        message="Chưa thấy dòng địa danh và ngày tháng năm ban hành/ký kết chuẩn (VD: Hà Nội, ngày ... tháng ... năm ...).",
                        suggestion="Bổ sung địa danh và ngày tháng năm ban hành/ký kết.",
                    )
                )

        # 3. administrative.signature_block (Khối chữ ký cuối văn bản)
        sig_rule = rules.get("signature_block", {})
        if sig_rule.get("enabled", True):
            has_sig = any(
                kw in tail_text
                for kw in ("đại diện", "người lao động", "người sử dụng lao động", "giám đốc", "bên a", "bên b", "ký", "họ tên", "người lập")
            )
            if not has_sig:
                issues.append(
                    FormatIssue(
                        rule_code="administrative.signature_block",
                        category="administrative",
                        severity=sig_rule.get("severity", "warning"),
                        location="Phần cuối văn bản",
                        message="Thiếu khối chữ ký / xác nhận của các bên hoặc người có thẩm quyền ở cuối văn bản.",
                        suggestion="Bổ sung khu vực ký tên, đóng dấu và chức danh ở cuối văn bản.",
                    )
                )

        return issues

    def _check_page(self, pages_info: list[dict[str, Optional[float]]], page_cfg: dict[str, Any]) -> list[FormatIssue]:
        issues: list[FormatIssue] = []
        if not pages_info:
            return issues

        size_rule = page_cfg.get("size_mm", {})
        margin_rule = page_cfg.get("margin_mm", {})

        for idx, p in enumerate(pages_info, start=1):
            w, h = p.get("width_mm"), p.get("height_mm")
            if size_rule.get("enabled", True) and w and h:
                tol = float(size_rule.get("tolerance_mm", 3.0))
                standards = size_rule.get("standard_sizes_mm", [])
                matched = False
                for std in standards:
                    sw, sh = float(std["width"]), float(std["height"])
                    if (abs(w - sw) <= tol and abs(h - sh) <= tol) or (abs(w - sh) <= tol and abs(h - sw) <= tol):
                        matched = True
                        break
                if standards and not matched:
                    issues.append(
                        FormatIssue(
                            rule_code="page.size_mm",
                            category="page",
                            severity=size_rule.get("severity", "info"),
                            location=f"Section trang #{idx}",
                            message=f"Khổ giấy {w}×{h}mm không khớp các khổ chuẩn (A4, A5, Letter, Legal).",
                            suggestion="Đặt khổ giấy chuẩn A4 (210×297mm).",
                        )
                    )

            if margin_rule.get("enabled", True):
                min_m = float(margin_rule.get("min_mm", 10.0))
                max_m = float(margin_rule.get("max_mm", 50.0))
                tol_m = float(margin_rule.get("tolerance_mm", 0.5))
                for side in ("top_mm", "bottom_mm", "left_mm", "right_mm"):
                    val = p.get(side)
                    if val is None:
                        continue
                    if val < (min_m - tol_m) or val > (max_m + tol_m):
                        issues.append(
                            FormatIssue(
                                rule_code="page.margin_mm",
                                category="page",
                                severity=margin_rule.get("severity", "warning"),
                                location=f"Section trang #{idx} ({side.replace('_mm', '')})",
                                message=f"Lề trang {val}mm nằm ngoài khoảng cho phép ({min_m}mm - {max_m}mm).",
                                suggestion=f"Điều chỉnh lề về khoảng {min_m}mm - {max_m}mm.",
                            )
                        )

        return issues


# Giữ alias tương thích ngược
EnterpriseFormatChecker = RuleEngine
