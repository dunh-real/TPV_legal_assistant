import re
from pathlib import Path
from typing import Optional
from uuid import NAMESPACE_OID, uuid5

from src.core.config import get_settings
from src.models.schemas import (
    ArticleNode,
    ChapterNode,
    ChunkingResult,
    ClauseChunk,
    GraphRelation,
    IngestMetadataOverride,
    LegalDocumentMetadata,
    SectionNode,
)
from src.services.rewrite_service import (
    DOC_NUMBER_REGEX,
    LegalDocumentRewriteService,
    slugify_identifier,
)


CHAPTER_HEADER_RE = re.compile(r"^#\s+(.+)$")
SECTION_HEADER_RE = re.compile(r"^##\s+(.+)$")
ARTICLE_HEADER_RE = re.compile(r"^###\s+(Điều\s+(\d+[a-zđ]?)\b[\.:]?\s*(.*))$", re.IGNORECASE)
CLAUSE_START_RE = re.compile(r"^(?:\*\*(\d+)\.\*\*|(\d+)\.)\s*(.*)$")
POINT_START_RE = re.compile(r"^([a-zđ])\)\s*(.*)$", re.IGNORECASE)

# Regex bắt tham chiếu chéo tiếng Việt
EXTERNAL_ARTICLE_REF_RE = re.compile(
    r"Điều\s+(\d+[a-zđ]?)\s+(?:của\s+)?(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Pháp\s+lệnh)?[^.;\n]{0,60}?"
    r"(?:số\s+)?(" + DOC_NUMBER_REGEX.pattern + r")",
    re.IGNORECASE,
)
ARTICLE_RANGE_REF_RE = re.compile(
    r"từ\s+Điều\s+(\d+)\s+đến\s+Điều\s+(\d+)",
    re.IGNORECASE,
)
MULTI_ARTICLES_REF_RE = re.compile(
    r"(?:các\s+điều|Điều)\s+(\d+[a-zđ]?(?:\s*,\s*(?:Điều\s+)?\d+[a-zđ]?)*(?:\s+(?:và|hoặc)\s+(?:Điều\s+)?\d+[a-zđ]?)?)",
    re.IGNORECASE,
)


def make_qdrant_uuid(node_id: str) -> str:
    """Sinh UUID5 cố định từ node_id để đảm bảo idempotent upsert trên Qdrant."""
    return str(uuid5(NAMESPACE_OID, node_id))


class ChunkingService:
    """
    Chunking theo cấu trúc văn bản quy phạm pháp luật Việt Nam:
    - Tầng Graph / Parent (Neo4j): LegalDocument -> Chapter -> Section -> Article -> Clause
    - Tầng Vector / Child (Qdrant): Clause / Point với Kế thừa câu dẫn (Lead-in Inheritance)
      và Tiêm ngữ cảnh phân cấp (Contextual Header Injection).
    - Tự động trích xuất các cạnh tham chiếu chéo (REFERENCES / AMENDS / GUIDES / REPLACES).
    """

    def __init__(
        self,
        max_clause_chars: Optional[int] = None,
        adaptive_parent_max_words: Optional[int] = None,
    ):
        settings = get_settings()
        self.max_clause_chars = max_clause_chars or settings.max_clause_chars
        self.adaptive_parent_max_words = adaptive_parent_max_words or settings.adaptive_parent_max_words
        self.rewrite_service = LegalDocumentRewriteService()

    def process_file(
        self,
        file_path: str | Path,
        override: Optional[IngestMetadataOverride] = None,
    ) -> ChunkingResult:
        metadata, structured_md = self.rewrite_service.parse_and_rewrite(file_path, override=override)
        return self.process_markdown(structured_md, metadata_override=metadata)

    def process_markdown(
        self,
        markdown_text: str,
        metadata_override: Optional[LegalDocumentMetadata] = None,
    ) -> ChunkingResult:
        raw_meta, body = self.rewrite_service.extract_frontmatter(markdown_text)
        if metadata_override is not None:
            doc_meta = metadata_override
        else:
            doc_meta = self.rewrite_service.extract_metadata(
                lines=markdown_text.splitlines(),
                existing_meta=raw_meta,
            )

        chapters: list[ChapterNode] = []
        sections: list[SectionNode] = []
        articles: list[ArticleNode] = []
        clauses: list[ClauseChunk] = []
        relations: list[GraphRelation] = []
        seen_relations: set[tuple[str, str, str]] = set()

        def add_relation(
            source_id: str,
            source_label: str,
            target_id: str,
            target_label: str,
            relation_type: str,
            raw_mention: str = "",
        ) -> None:
            if source_id == target_id:
                return
            key = (source_id, target_id, relation_type)
            if key not in seen_relations:
                seen_relations.add(key)
                relations.append(
                    GraphRelation(
                        source_id=source_id,
                        source_label=source_label,  # type: ignore[arg-type]
                        target_id=target_id,
                        target_label=target_label,  # type: ignore[arg-type]
                        relation_type=relation_type,  # type: ignore[arg-type]
                        raw_mention=raw_mention,
                    )
                )

        # 1. Cạnh quan hệ cấp Văn bản (AMENDS / GUIDES / REPLACES)
        for target_num in doc_meta.amends_documents:
            add_relation(doc_meta.doc_id, "LegalDocument", slugify_identifier(target_num), "LegalDocument", "AMENDS", target_num)
        for target_num in doc_meta.guides_documents:
            add_relation(doc_meta.doc_id, "LegalDocument", slugify_identifier(target_num), "LegalDocument", "GUIDES", target_num)
        for target_num in doc_meta.replaces_documents:
            add_relation(doc_meta.doc_id, "LegalDocument", slugify_identifier(target_num), "LegalDocument", "REPLACES", target_num)

        # 2. Duyệt từng dòng theo máy trạng thái Chương -> Mục -> Điều
        current_chapter: Optional[ChapterNode] = None
        current_section: Optional[SectionNode] = None

        current_article_heading: Optional[str] = None
        current_article_num: Optional[str] = None
        current_article_lines: list[str] = []
        article_order = 0
        clause_global_order = 0

        def flush_article() -> None:
            nonlocal article_order, clause_global_order
            if not current_article_heading or not current_article_num:
                return

            article_order += 1
            art_num_clean = current_article_num.lower()
            article_id = f"{doc_meta.doc_id}:Dieu_{art_num_clean}"
            body_text = "\n".join(current_article_lines).strip()
            full_article_text = f"{current_article_heading}\n{body_text}".strip()
            word_count = len(full_article_text.split())

            article_clauses = self._split_article_into_clauses(
                doc_meta=doc_meta,
                chapter_title=current_chapter.title if current_chapter else "",
                section_title=current_section.title if current_section else "",
                article_id=article_id,
                article_heading=current_article_heading,
                article_lines=current_article_lines,
                start_order=clause_global_order,
            )
            clause_global_order += len(article_clauses)

            is_definition_article = (
                "giải thích từ ngữ" in current_article_heading.lower() and len(article_clauses) >= 6
            )
            is_oversized = word_count > self.adaptive_parent_max_words or is_definition_article

            article_node = ArticleNode(
                node_id=article_id,
                doc_id=doc_meta.doc_id,
                doc_number=doc_meta.number,
                doc_title=doc_meta.title,
                chapter_id=current_chapter.node_id if current_chapter else None,
                chapter_title=current_chapter.title if current_chapter else "",
                section_id=current_section.node_id if current_section else None,
                section_title=current_section.title if current_section else "",
                article_num=art_num_clean,
                heading=current_article_heading,
                full_text=full_article_text,
                word_count=word_count,
                is_oversized=is_oversized,
                status=doc_meta.expiration_date,
                order=article_order,
            )
            articles.append(article_node)
            clauses.extend(article_clauses)

            # Bóc tách tham chiếu chéo từ nội dung Điều
            extracted_rels = self._extract_article_relations(
                doc_meta=doc_meta,
                article_id=article_id,
                article_num=art_num_clean,
                text=full_article_text,
            )
            for rel in extracted_rels:
                add_relation(
                    rel.source_id,
                    rel.source_label,
                    rel.target_id,
                    rel.target_label,
                    rel.relation_type,
                    rel.raw_mention,
                )

        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            m_chap = CHAPTER_HEADER_RE.match(line)
            if m_chap:
                flush_article()
                current_article_heading = None
                current_article_num = None
                current_article_lines = []
                current_section = None

                chap_title = m_chap.group(1).strip()
                chap_order = len(chapters) + 1
                m_code = re.match(r"^(Chương\s+[IVXLCDM\d]+|Phần\s+[\w\d]+)", chap_title, re.IGNORECASE)
                chap_code = slugify_identifier(m_code.group(1)) if m_code else f"CHUONG_{chap_order}"
                current_chapter = ChapterNode(
                    node_id=f"{doc_meta.doc_id}:{chap_code}",
                    doc_id=doc_meta.doc_id,
                    chapter_code=chap_code,
                    title=chap_title,
                    order=chap_order,
                )
                chapters.append(current_chapter)
                continue

            m_sec = SECTION_HEADER_RE.match(line)
            if m_sec:
                flush_article()
                current_article_heading = None
                current_article_num = None
                current_article_lines = []

                sec_title = m_sec.group(1).strip()
                sec_order = len(sections) + 1
                m_scode = re.match(r"^((?:Tiểu\s+)?Mục\s+[IVXLCDM\d]+)", sec_title, re.IGNORECASE)
                sec_code = slugify_identifier(m_scode.group(1)) if m_scode else f"MUC_{sec_order}"
                parent_prefix = current_chapter.node_id if current_chapter else doc_meta.doc_id
                current_section = SectionNode(
                    node_id=f"{parent_prefix}:{sec_code}",
                    doc_id=doc_meta.doc_id,
                    chapter_id=current_chapter.node_id if current_chapter else None,
                    section_code=sec_code,
                    title=sec_title,
                    order=sec_order,
                )
                sections.append(current_section)
                continue

            m_art = ARTICLE_HEADER_RE.match(line)
            if m_art:
                flush_article()
                current_article_heading = m_art.group(1).strip()
                current_article_num = m_art.group(2).strip()
                current_article_lines = []
                continue

            if current_article_heading is not None:
                current_article_lines.append(line)

        flush_article()

        # Fallback nếu văn bản ngắn không chia theo "Điều X" (VD: Quyết định / Công văn ngắn)
        if not articles and body.strip():
            fallback_article_id = f"{doc_meta.doc_id}:Dieu_1"
            clean_body = body.strip()
            articles.append(
                ArticleNode(
                    node_id=fallback_article_id,
                    doc_id=doc_meta.doc_id,
                    doc_number=doc_meta.number,
                    doc_title=doc_meta.title,
                    article_num="1",
                    heading=doc_meta.title,
                    full_text=clean_body,
                    word_count=len(clean_body.split()),
                    is_oversized=False,
                    status=doc_meta.expiration_date,
                    order=1,
                )
            )
            clauses.extend(
                self._split_article_into_clauses(
                    doc_meta=doc_meta,
                    chapter_title="",
                    section_title="",
                    article_id=fallback_article_id,
                    article_heading=doc_meta.title,
                    article_lines=clean_body.splitlines(),
                    start_order=0,
                )
            )

        return ChunkingResult(
            document=doc_meta,
            chapters=chapters,
            sections=sections,
            articles=articles,
            clauses=clauses,
            relations=relations,
        )

    def _build_contextual_embedding_text(
        self,
        doc_meta: LegalDocumentMetadata,
        chapter_title: str,
        section_title: str,
        article_heading: str,
        clause_label: str,
        raw_text: str,
    ) -> str:
        """Tiêm đường dẫn phân cấp của điều luật vào đầu đoạn văn trước khi tạo vector embedding."""
        breadcrumb = [f"{doc_meta.title} ({doc_meta.number})"]
        if chapter_title:
            breadcrumb.append(chapter_title)
        if section_title:
            breadcrumb.append(section_title)
        breadcrumb.append(article_heading)
        if clause_label:
            breadcrumb.append(clause_label)
        header = " | ".join(breadcrumb)
        return f"[{header}]\n{raw_text}"

    def _split_article_into_clauses(
        self,
        doc_meta: LegalDocumentMetadata,
        chapter_title: str,
        section_title: str,
        article_id: str,
        article_heading: str,
        article_lines: list[str],
        start_order: int,
    ) -> list[ClauseChunk]:
        """
        Tách Điều thành các Khoản / Điểm có Kế thừa câu dẫn (Lead-in Inheritance):
        - Nếu Điều không đánh số Khoản 1, 2...: giữ hoặc tách theo Điểm kèm câu dẫn của Điều.
        - Nếu Khoản có nhiều Điểm a), b), đ) và dài quá max_clause_chars: tách Điểm kèm câu dẫn đầu Khoản.
        """
        raw_clauses: list[tuple[str, list[str]]] = []
        intro_lines: list[str] = []
        current_num: Optional[str] = None
        current_lines: list[str] = []

        for line in article_lines:
            m_clause = CLAUSE_START_RE.match(line)
            if m_clause:
                if current_num is not None:
                    raw_clauses.append((current_num, current_lines))
                current_num = m_clause.group(1) or m_clause.group(2)
                first_content = m_clause.group(3).strip()
                current_lines = [f"{current_num}. {first_content}".strip()]
            else:
                if current_num is None:
                    intro_lines.append(line)
                else:
                    current_lines.append(line)

        if current_num is not None:
            raw_clauses.append((current_num, current_lines))

        # Trường hợp Điều không đánh số Khoản (chỉ có đoạn văn hoặc vào thẳng Điểm a, b, c)
        if not raw_clauses:
            content_lines = intro_lines if intro_lines else [article_heading]
            raw_clauses.append(("0", content_lines))
            intro_lines = []
        elif intro_lines:
            # Ghép đoạn dẫn chung đầu Điều vào Khoản đầu tiên để không sót câu mở đầu
            first_num, first_lines = raw_clauses[0]
            raw_clauses[0] = (first_num, intro_lines + first_lines)

        chunks: list[ClauseChunk] = []
        order_counter = start_order

        for clause_num, c_lines in raw_clauses:
            full_clause_text = "\n".join(c_lines).strip()
            if not full_clause_text:
                continue

            base_label = "Toàn điều" if clause_num == "0" else f"Khoản {clause_num}"
            base_id_suffix = "Noi_dung" if clause_num == "0" else f"Khoan_{clause_num}"

            # Nếu Khoản gọn trong ngưỡng cho phép -> giữ nguyên cả Khoản làm 1 Child chunk
            if len(full_clause_text) <= self.max_clause_chars:
                order_counter += 1
                node_id = f"{article_id}:{base_id_suffix}"
                chunks.append(
                    ClauseChunk(
                        node_id=node_id,
                        qdrant_point_id=make_qdrant_uuid(node_id),
                        article_id=article_id,
                        doc_id=doc_meta.doc_id,
                        doc_number=doc_meta.number,
                        doc_title=doc_meta.title,
                        chapter_title=chapter_title,
                        section_title=section_title,
                        article_heading=article_heading,
                        clause_label=base_label,
                        raw_text=full_clause_text,
                        embedding_text=self._build_contextual_embedding_text(
                            doc_meta, chapter_title, section_title, article_heading, base_label, full_clause_text
                        ),
                        status=doc_meta.expiration_date,
                        order=order_counter,
                    )
                )
                continue

            # Nếu Khoản dài -> kiểm tra xem có các Điểm a), b), ..., đ) không để tách kèm câu dẫn
            lead_in_lines: list[str] = []
            points: list[tuple[str, list[str]]] = []
            cur_pt_letter: Optional[str] = None
            cur_pt_lines: list[str] = []

            for ln in c_lines:
                m_pt = POINT_START_RE.match(ln)
                if m_pt:
                    if cur_pt_letter is not None:
                        points.append((cur_pt_letter, cur_pt_lines))
                    cur_pt_letter = m_pt.group(1).lower()
                    cur_pt_lines = [f"{cur_pt_letter}) {m_pt.group(2).strip()}"]
                else:
                    if cur_pt_letter is None:
                        lead_in_lines.append(ln)
                    else:
                        cur_pt_lines.append(ln)

            if cur_pt_letter is not None:
                points.append((cur_pt_letter, cur_pt_lines))

            if points:
                lead_in_text = " ".join(lead_in_lines).strip()
                for idx, (pt_letter, pt_lines) in enumerate(points, start=1):
                    pt_body = "\n".join(pt_lines).strip()
                    inherited_text = f"{lead_in_text}\n{pt_body}".strip() if lead_in_text else pt_body
                    pt_slug = "dd" if pt_letter == "đ" else pt_letter
                    pt_label = f"{base_label} Điểm {pt_letter}" if clause_num != "0" else f"Điểm {pt_letter}"
                    node_id = f"{article_id}:{base_id_suffix}:Diem_{pt_slug}_{idx}"
                    order_counter += 1
                    chunks.append(
                        ClauseChunk(
                            node_id=node_id,
                            qdrant_point_id=make_qdrant_uuid(node_id),
                            article_id=article_id,
                            doc_id=doc_meta.doc_id,
                            doc_number=doc_meta.number,
                            doc_title=doc_meta.title,
                            chapter_title=chapter_title,
                            section_title=section_title,
                            article_heading=article_heading,
                            clause_label=pt_label,
                            raw_text=inherited_text,
                            embedding_text=self._build_contextual_embedding_text(
                                doc_meta, chapter_title, section_title, article_heading, pt_label, inherited_text
                            ),
                            status=doc_meta.expiration_date,
                            order=order_counter,
                        )
                    )
            else:
                # Khoản dài không chia Điểm -> tách theo mệnh đề (; hoặc .) nhưng giữ câu đầu làm ngữ cảnh
                sub_parts = self._split_long_paragraph_with_context(full_clause_text)
                for part_idx, sub_text in enumerate(sub_parts, start=1):
                    order_counter += 1
                    suffix = f"{base_id_suffix}:Phan_{part_idx}" if len(sub_parts) > 1 else base_id_suffix
                    node_id = f"{article_id}:{suffix}"
                    chunks.append(
                        ClauseChunk(
                            node_id=node_id,
                            qdrant_point_id=make_qdrant_uuid(node_id),
                            article_id=article_id,
                            doc_id=doc_meta.doc_id,
                            doc_number=doc_meta.number,
                            doc_title=doc_meta.title,
                            chapter_title=chapter_title,
                            section_title=section_title,
                            article_heading=article_heading,
                            clause_label=base_label,
                            raw_text=sub_text,
                            embedding_text=self._build_contextual_embedding_text(
                                doc_meta, chapter_title, section_title, article_heading, base_label, sub_text
                            ),
                            status=doc_meta.expiration_date,
                            order=order_counter,
                        )
                    )

        return chunks

    def _split_long_paragraph_with_context(self, text: str) -> list[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+", text) if s.strip()]
        if len(sentences) <= 1:
            return [text]

        results: list[str] = []
        current: list[str] = []
        current_len = 0

        for sent in sentences:
            if current and current_len + len(sent) + 1 > self.max_clause_chars:
                results.append(" ".join(current))
                # Giữ gối đầu câu trước ngắn gọn để không đứt mạch
                overlap = [current[-1]] if len(current[-1]) < 220 else []
                current = overlap + [sent]
                current_len = sum(len(x) for x in current)
            else:
                current.append(sent)
                current_len += len(sent) + 1

        if current:
            results.append(" ".join(current))
        return results

    def _extract_article_relations(
        self,
        doc_meta: LegalDocumentMetadata,
        article_id: str,
        article_num: str,
        text: str,
    ) -> list[GraphRelation]:
        """Quét nội dung Điều để tìm tham chiếu nội bộ và tham chiếu sang văn bản pháp luật khác."""
        relations: list[GraphRelation] = []
        external_spans: list[tuple[int, int]] = []

        # 1. Tham chiếu Điều cụ thể thuộc văn bản khác (VD: "Điều 15 của Nghị định số 145/2020/NĐ-CP")
        for m_ext in EXTERNAL_ARTICLE_REF_RE.finditer(text):
            target_art = m_ext.group(1).lower()
            target_doc_num = m_ext.group(2).upper()
            target_doc_id = slugify_identifier(target_doc_num)
            external_spans.append(m_ext.span())

            if target_doc_id != doc_meta.doc_id:
                snippet = text[max(0, m_ext.start() - 40) : m_ext.end()].lower()
                rel_type = "AMENDS" if "sửa đổi" in snippet or "bổ sung" in snippet else "REFERENCES"
                relations.append(
                    GraphRelation(
                        source_id=article_id,
                        source_label="Article",
                        target_id=f"{target_doc_id}:Dieu_{target_art}",
                        target_label="Article",
                        relation_type=rel_type,  # type: ignore[arg-type]
                        raw_mention=m_ext.group(0).strip(),
                    )
                )

        # 2. Tham chiếu sang Văn bản khác nói chung (không nêu rõ số Điều)
        for m_doc in DOC_NUMBER_REGEX.finditer(text):
            if any(start <= m_doc.start() and m_doc.end() <= end for start, end in external_spans):
                continue
            target_doc_num = m_doc.group(1).upper()
            target_doc_id = slugify_identifier(target_doc_num)
            if target_doc_id != doc_meta.doc_id:
                relations.append(
                    GraphRelation(
                        source_id=article_id,
                        source_label="Article",
                        target_id=target_doc_id,
                        target_label="LegalDocument",
                        relation_type="REFERENCES",
                        raw_mention=target_doc_num,
                    )
                )

        # Bỏ phần tiêu đề dòng đầu tiên ("Điều 36. ...") và các đoạn tham chiếu ngoại để quét tham chiếu nội bộ chính xác
        lines = text.splitlines()
        body_only = "\n".join(lines[1:]) if len(lines) > 1 else ""
        masked_body = body_only
        for m_ext in EXTERNAL_ARTICLE_REF_RE.finditer(body_only):
            masked_body = masked_body.replace(m_ext.group(0), " ")

        # Bỏ các cụm "Điều X của Luật/Bộ luật/Nghị định khác" không có số hiệu để tránh nối nhầm vào văn bản hiện tại
        masked_body = re.sub(
            r"Điều\s+\d+[a-zđ]?\s+(?:của\s+)?(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư)\s+(?!này\b)[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]",
            " ",
            masked_body,
        )

        # 3. Dải Điều nội bộ: "từ Điều 35 đến Điều 38"
        for m_range in ARTICLE_RANGE_REF_RE.finditer(masked_body):
            start_n, end_n = int(m_range.group(1)), int(m_range.group(2))
            if 0 < end_n - start_n <= 20:
                for n in range(start_n, end_n + 1):
                    if str(n) != article_num:
                        relations.append(
                            GraphRelation(
                                source_id=article_id,
                                source_label="Article",
                                target_id=f"{doc_meta.doc_id}:Dieu_{n}",
                                target_label="Article",
                                relation_type="REFERENCES",
                                raw_mention=m_range.group(0),
                            )
                        )

        # 4. Danh sách Điều nội bộ: "Điều 36" hoặc "các điều 36, 37 và 38"
        for m_multi in MULTI_ARTICLES_REF_RE.finditer(masked_body):
            nums_block = m_multi.group(1)
            for ref_num in re.findall(r"\b(\d+[a-zđ]?)\b", nums_block, re.IGNORECASE):
                ref_clean = ref_num.lower()
                if ref_clean != article_num:
                    relations.append(
                        GraphRelation(
                            source_id=article_id,
                            source_label="Article",
                            target_id=f"{doc_meta.doc_id}:Dieu_{ref_clean}",
                            target_label="Article",
                            relation_type="REFERENCES",
                            raw_mention=m_multi.group(0).strip(),
                        )
                    )

        return relations
