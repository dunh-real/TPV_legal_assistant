import os
import re
import unicodedata
from pathlib import Path
from typing import Optional

import yaml

from src.models.schemas import IngestMetadataOverride, LegalDocumentMetadata


DOC_TYPE_PATTERNS: list[tuple[str, str]] = [
    (r"^BỘ\s+LUẬT\b", "Bộ luật"),
    (r"^LUẬT\b", "Luật"),
    (r"^PHÁP\s+LỆNH\b", "Pháp lệnh"),
    (r"^NGHỊ\s+ĐỊNH\b", "Nghị định"),
    (r"^THÔNG\s+TƯ\s+LIÊN\s+TỊCH\b", "Thông tư liên tịch"),
    (r"^THÔNG\s+TƯ\b", "Thông tư"),
    (r"^NGHỊ\s+QUYẾT\b", "Nghị quyết"),
    (r"^QUYẾT\s+ĐỊNH\b", "Quyết định"),
]

DOC_NUMBER_REGEX = re.compile(
    r"\b(\d{1,4}/\d{4}/(?:QH\d+|UBTVQH\d+|NĐ-CP|TTLT-[A-ZĐ0-9-]+|TT-[A-ZĐ0-9-]+|NQ-[A-ZĐ0-9-]+|QĐ-[A-ZĐ0-9-]+|L-CTN))\b",
    re.IGNORECASE,
)

GARBAGE_LINES = {
    "Nội dung",
    "Thuộc tính",
    "Lược đồ",
    "Lịch sử",
    "Văn bản gốc",
    "Tải về",
    "100%",
    "Hiển thị chi tiết cập nhật",
    "QUỐC HỘI",
    "CHÍNH PHỦ",
    "--------",
    "---------------",
    "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
    "Độc lập - Tự do - Hạnh phúc",
}


def slugify_identifier(raw: str) -> str:
    """Chuẩn hóa số hiệu hoặc tên văn bản thành ID an toàn, nhất quán cho Neo4j."""
    text = raw.strip().upper()
    text = text.replace("Đ", "D").replace("đ", "d")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^A-Z0-9]+", "_", text).strip("_")
    return text or "UNKNOWN_DOC"


class LegalDocumentRewriteService:
    """
    Đọc văn bản pháp luật tự nạp (.txt, .md, .docx, .pdf), trích xuất Metadata
    và chuẩn hóa về định dạng Markdown phân cấp (Chương -> Mục -> Điều -> Khoản -> Điểm).
    """

    def load_raw_text(self, file_path: str | Path) -> str:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {path}")

        ext = path.suffix.lower()
        if ext in {".txt", ".md"}:
            return path.read_text(encoding="utf-8-sig")

        if ext == ".docx":
            from docx import Document

            doc = Document(str(path))
            blocks: list[str] = []
            for para in doc.paragraphs:
                if para.text and para.text.strip():
                    blocks.append(para.text.strip())
            for table in doc.tables:
                for row in table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                    if cells:
                        blocks.append(" | ".join(cells))
            return "\n".join(blocks)

        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            return "\n".join(pages)

        raise ValueError(f"Định dạng file '{ext}' chưa được hỗ trợ. Hỗ trợ: .txt, .md, .docx, .pdf")

    def extract_frontmatter(self, text: str) -> tuple[dict, str]:
        """Tách YAML frontmatter (nếu file .md đã có sẵn) và phần nội dung."""
        normalized = text.replace("\r\n", "\n")
        match = re.match(r"^---\n(.*?)\n---\n(.*)$", normalized, re.DOTALL)
        if not match:
            return {}, normalized

        yaml_block, body = match.group(1), match.group(2)
        try:
            parsed = yaml.safe_load(yaml_block)
            if isinstance(parsed, dict):
                return parsed, body
        except yaml.YAMLError:
            pass

        fallback: dict[str, str] = {}
        for key in ("title", "number", "doc_type", "effective_date", "promulgation_date", "expiration_date", "update_date"):
            m = re.search(rf"^{key}\s*:\s*[\"']?(.*?)[\"']?\s*$", yaml_block, re.IGNORECASE | re.MULTILINE)
            if m:
                fallback[key] = m.group(1).strip()
        return fallback, body

    def extract_metadata(
        self,
        lines: list[str],
        existing_meta: Optional[dict] = None,
        override: Optional[IngestMetadataOverride] = None,
        fallback_name: str = "Văn bản pháp luật",
    ) -> LegalDocumentMetadata:
        existing_meta = existing_meta or {}

        title = str(existing_meta.get("title") or "").strip()
        number = str(existing_meta.get("number") or "").strip()
        doc_type = str(existing_meta.get("doc_type") or "").strip()
        promulgation_date = str(existing_meta.get("promulgation_date") or "").strip()
        effective_date = str(existing_meta.get("effective_date") or "").strip()
        expiration_date = str(existing_meta.get("expiration_date") or "").strip()
        update_date = str(existing_meta.get("update_date") or "").strip()

        amends_docs: list[str] = list(existing_meta.get("amends_documents") or [])
        guides_docs: list[str] = list(existing_meta.get("guides_documents") or [])
        replaces_docs: list[str] = list(existing_meta.get("replaces_documents") or [])

        header_limit = min(80, len(lines))
        for i in range(header_limit):
            line = lines[i].strip().lstrip("#").strip()
            if not line or line in GARBAGE_LINES:
                continue

            # Dừng quét phần header ngay khi bước vào nội dung chính của văn bản luật
            if re.match(r"^(Căn cứ|Chương\s+[IVXLCDM\d]+|Phần\s+|Điều\s+\d+)", line, re.IGNORECASE):
                break

            # 1. Nhận diện Loại văn bản & Tên văn bản
            if not title or title == "Chưa xác định":
                for pattern, dtype in DOC_TYPE_PATTERNS:
                    if re.match(pattern, line, re.IGNORECASE) and not re.match(
                        r"^(Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết|Quyết định)\s+số\s*:",
                        line,
                        re.IGNORECASE,
                    ):
                        doc_type = doc_type or dtype
                        title_parts = [line]
                        # Ghép các dòng tiêu đề viết hoa liên tiếp phía dưới
                        j = i + 1
                        while j < min(i + 5, header_limit):
                            nxt = lines[j].strip()
                            if not nxt:
                                j += 1
                                continue
                            if (
                                nxt in GARBAGE_LINES
                                or re.match(r"^(Căn cứ|Chương|Phần|Điều|Số:?|Luật số:?)", nxt, re.IGNORECASE)
                                or re.search(r"ngày\s+\d+\s+tháng", nxt, re.IGNORECASE)
                            ):
                                break
                            if nxt.isupper() or (len(title_parts) == 1 and len(nxt) < 180 and not nxt.endswith(".")):
                                title_parts.append(nxt)
                                j += 1
                            else:
                                break
                        title = " ".join(title_parts)
                        break

            # 2. Số hiệu văn bản
            if not number or number == "Chưa xác định":
                m_num = DOC_NUMBER_REGEX.search(line)
                if m_num and ("số" in line.lower() or i < 25):
                    number = m_num.group(1).upper()
                elif re.search(r"(?:luật|nghị định|thông tư|nghị quyết|số)\s*:\s*([A-Za-zĐđ0-9/-]+)", line, re.IGNORECASE):
                    m_generic = re.search(
                        r"(?:luật|nghị định|thông tư|nghị quyết|số)\s*:\s*([A-Za-zĐđ0-9/-]+)",
                        line,
                        re.IGNORECASE,
                    )
                    if m_generic:
                        number = m_generic.group(1).upper()

            # 3. Ngày ban hành
            if not promulgation_date or promulgation_date == "Chưa xác định":
                m_date = re.search(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", line, re.IGNORECASE)
                if m_date:
                    promulgation_date = f"{int(m_date.group(1)):02d}/{int(m_date.group(2)):02d}/{m_date.group(3)}"

            # 4. Ngày hiệu lực & Cập nhật (từ header VBPL nếu có)
            if "ngày có hiệu lực" in line.lower() and (not effective_date or effective_date == "Chưa xác định"):
                after_colon = line.split(":", 1)[1].strip() if ":" in line else ""
                if after_colon:
                    effective_date = after_colon
                elif i + 1 < len(lines):
                    effective_date = lines[i + 1].strip()

            if "ngày cập nhật" in line.lower() and (not update_date or update_date == "Chưa xác định"):
                after_colon = line.split(":", 1)[1].strip() if ":" in line else ""
                if after_colon:
                    update_date = after_colon
                elif i + 1 < len(lines):
                    update_date = lines[i + 1].strip()

            if "hết hiệu lực" in line.lower() and not expiration_date:
                expiration_date = line

        # Quét phần cuối văn bản để tìm ngày hiệu lực & văn bản bị thay thế / sửa đổi / hướng dẫn
        full_text_joined = "\n".join(lines)
        if not effective_date or effective_date == "Chưa xác định":
            m_eff = re.search(
                r"có hiệu lực(?:\s+thi hành)?\s+(?:kể\s+)?từ\s+ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})",
                full_text_joined,
                re.IGNORECASE,
            )
            if m_eff:
                effective_date = f"{int(m_eff.group(1)):02d}/{int(m_eff.group(2)):02d}/{m_eff.group(3)}"

        # Tự động bóc tách quan hệ cấp văn bản (Hướng dẫn / Sửa đổi / Thay thế)
        for m_guide in re.finditer(
            r"quy định chi tiết[^.\n]{0,120}?số\s+(" + DOC_NUMBER_REGEX.pattern + r")",
            full_text_joined,
            re.IGNORECASE,
        ):
            num = m_guide.group(1).upper()
            if num != number and num not in guides_docs:
                guides_docs.append(num)

        for m_amend in re.finditer(
            r"sửa đổi,\s*bổ sung[^.\n]{0,120}?số\s+(" + DOC_NUMBER_REGEX.pattern + r")",
            full_text_joined,
            re.IGNORECASE,
        ):
            num = m_amend.group(1).upper()
            if num != number and num not in amends_docs:
                amends_docs.append(num)

        for m_rep in re.finditer(
            r"thay thế[^.\n]{0,140}?số\s+(" + DOC_NUMBER_REGEX.pattern + r")",
            full_text_joined,
            re.IGNORECASE,
        ):
            num = m_rep.group(1).upper()
            if num != number and num not in replaces_docs:
                replaces_docs.append(num)

        for m_rep_before in re.finditer(
            r"số\s+(" + DOC_NUMBER_REGEX.pattern + r")[^.\n]{0,80}?hết hiệu lực kể từ ngày",
            full_text_joined,
            re.IGNORECASE,
        ):
            num = m_rep_before.group(1).upper()
            if num != number and num not in replaces_docs:
                replaces_docs.append(num)

        # Áp dụng ghi đè thủ công nếu người dùng truyền vào
        if override:
            if override.title:
                title = override.title.strip()
            if override.number:
                number = override.number.strip().upper()
            if override.doc_type:
                doc_type = override.doc_type.strip()
            if override.promulgation_date:
                promulgation_date = override.promulgation_date.strip()
            if override.effective_date:
                effective_date = override.effective_date.strip()
            if override.expiration_date:
                expiration_date = override.expiration_date.strip()
            if override.amends_documents:
                amends_docs = sorted(set(amends_docs + [d.upper() for d in override.amends_documents]))
            if override.guides_documents:
                guides_docs = sorted(set(guides_docs + [d.upper() for d in override.guides_documents]))
            if override.replaces_documents:
                replaces_docs = sorted(set(replaces_docs + [d.upper() for d in override.replaces_documents]))

        title = title if title and title != "Chưa xác định" else fallback_name
        number = number if number and number != "Chưa xác định" else slugify_identifier(fallback_name)
        if not doc_type:
            doc_type = "Văn bản pháp luật"
            for pattern, dtype in DOC_TYPE_PATTERNS:
                if re.match(pattern, title, re.IGNORECASE):
                    doc_type = dtype
                    break

        expiration_date = expiration_date if expiration_date and expiration_date != "Chưa xác định" else "Đang có hiệu lực"
        doc_id = slugify_identifier(number if number else title)

        return LegalDocumentMetadata(
            doc_id=doc_id,
            title=title,
            number=number,
            doc_type=doc_type,
            promulgation_date="" if promulgation_date == "Chưa xác định" else promulgation_date,
            effective_date="" if effective_date == "Chưa xác định" else effective_date,
            expiration_date=expiration_date,
            update_date="" if update_date == "Chưa xác định" else update_date,
            amends_documents=amends_docs,
            guides_documents=guides_docs,
            replaces_documents=replaces_docs,
        )

    def normalize_body_to_markdown(self, raw_body: str) -> str:
        """Chuẩn hóa nội dung văn bản luật về cấu trúc Markdown: # Chương, ## Mục, ### Điều."""
        lines = raw_body.replace("\r\n", "\n").split("\n")

        # Nếu file đã là Markdown chuẩn có '### Điều ' thì chỉ làm sạch nhẹ khoảng trắng
        if any(re.match(r"^###\s+Điều\s+\d+[a-zđ]?\b", ln.strip(), re.IGNORECASE) for ln in lines):
            cleaned = [ln.rstrip() for ln in lines]
            return "\n".join(cleaned).strip()

        processed: list[str] = []
        in_content_area = False
        i = 0

        while i < len(lines):
            line = lines[i].strip()
            if not line or line in GARBAGE_LINES:
                i += 1
                continue

            if not in_content_area:
                if re.match(r"^(Căn cứ|Phần\s+|Chương\s+[IVXLCDM\d]+|Điều\s+\d+[a-zđ]?[\.:])", line, re.IGNORECASE):
                    in_content_area = True
                else:
                    i += 1
                    continue

            # 1. Phần / Chương -> Header 1 (#)
            if re.match(r"^(?:Chương\s+[IVXLCDM\d]+|Phần\s+(?:thứ\s+)?[\w\d]+)\b", line, re.IGNORECASE):
                header_text = re.sub(r"^#+\s*", "", line)
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if (
                        next_line
                        and next_line.isupper()
                        and not re.match(
                            r"^(Điều\s+\d|Mục\s+[IVXLCDM\d]|Tiểu\s+mục\s+[IVXLCDM\d]|Chương\s+[IVXLCDM\d]|Phần\s+)",
                            next_line,
                            re.IGNORECASE,
                        )
                    ):
                        header_text = f"{header_text}: {next_line}"
                        i += 1
                processed.append(f"\n# {header_text}\n")

            # 2. Mục / Tiểu mục -> Header 2 (##)
            elif re.match(r"^(?:Mục|Tiểu\s+mục)\s+[IVXLCDM\d]+\b", line, re.IGNORECASE):
                header_text = re.sub(r"^#+\s*", "", line)
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if (
                        next_line
                        and (next_line.isupper() or len(next_line) < 120)
                        and not re.match(r"^(Điều|Mục|Tiểu mục|Chương)\s+", next_line, re.IGNORECASE)
                        and not re.match(r"^\d+\.", next_line)
                    ):
                        header_text = f"{header_text}: {next_line}"
                        i += 1
                processed.append(f"\n## {header_text}\n")

            # 3. Điều (kể cả Điều sửa đổi bổ sung như Điều 107a.) -> Header 3 (###)
            elif re.match(r"^Điều\s+\d+[a-zđ]?(?:[\.:]|\s*$)", line, re.IGNORECASE):
                header_text = re.sub(r"^#+\s*", "", line)
                # Nếu dòng hiện tại chỉ có "Điều 1." mà tiêu đề rớt xuống dòng dưới
                if re.match(r"^Điều\s+\d+[a-zđ]?[\.:]?\s*$", header_text, re.IGNORECASE) and i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    if next_line and not re.match(r"^\d+\.", next_line):
                        sep = " " if header_text.endswith((".", ":")) else ". "
                        header_text = f"{header_text}{sep}{next_line}"
                        i += 1
                processed.append(f"\n### {header_text}\n")

            # 4. Khoản (1., 2., ...)
            elif re.match(r"^(?:\*\*)?\d+\.(?:\*\*)?\s*\S*", line):
                clean_clause = re.sub(r"^\*\*(\d+\.)\*\*\s*", r"\1 ", line)
                m_clause = re.match(r"^(\d+\.)\s*(.*)$", clean_clause)
                if m_clause:
                    processed.append(f"\n**{m_clause.group(1)}** {m_clause.group(2)}")
                else:
                    processed.append(line)

            # 5. Điểm (a), b), đ), ...)
            elif re.match(r"^[a-zđ]\)\s+", line, re.IGNORECASE):
                processed.append(line)

            # 6. Nội dung thông thường
            else:
                processed.append(line)

            i += 1

        # Trường hợp file không có từ khóa mở đầu "Căn cứ/Chương/Điều" chuẩn
        if not processed:
            return raw_body.strip()

        return "\n".join(processed).strip()

    def parse_and_rewrite(
        self,
        input_path: str | Path,
        output_md_path: Optional[str | Path] = None,
        override: Optional[IngestMetadataOverride] = None,
    ) -> tuple[LegalDocumentMetadata, str]:
        """Đọc file bất kỳ (.txt/.md/.docx/.pdf), trả về (LegalDocumentMetadata, structured_markdown)."""
        path = Path(input_path)
        raw_text = self.load_raw_text(path)
        existing_meta, body = self.extract_frontmatter(raw_text)
        all_lines = raw_text.replace("\r\n", "\n").split("\n")

        metadata = self.extract_metadata(
            lines=all_lines,
            existing_meta=existing_meta,
            override=override,
            fallback_name=path.stem,
        )
        normalized_body = self.normalize_body_to_markdown(body)

        frontmatter_dict = metadata.model_dump()
        yaml_header = yaml.safe_dump(frontmatter_dict, allow_unicode=True, sort_keys=False).strip()
        final_markdown = f"---\n{yaml_header}\n---\n\n{normalized_body}\n"

        if output_md_path:
            out_path = Path(output_md_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(final_markdown, encoding="utf-8")

        return metadata, final_markdown


def convert_vbpl_txt_to_md(input_file: str, output_file: str) -> str:
    """Hàm tương thích ngược với phiên bản cũ."""
    service = LegalDocumentRewriteService()
    service.parse_and_rewrite(input_file, output_file)
    return os.path.abspath(output_file)
