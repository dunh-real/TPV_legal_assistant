import re
from collections import defaultdict
from pathlib import Path
from typing import Optional
from uuid import NAMESPACE_OID, uuid5

from src.core.config import get_settings
from src.models.schemas import (
    ArticleNode,
    ChapterNode,
    ChunkingResult,
    ClauseChunk,
    ConceptRelation,
    GraphRelation,
    IngestMetadataOverride,
    LegalConceptNode,
    LegalDocumentMetadata,
    ParentTopicUnit,
    SectionNode,
    SequentialArticleEdge,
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

# Regex bóc tách định nghĩa pháp lý trong Điều "Giải thích từ ngữ" (VD: "1. Người lao động là người làm việc...")
CONCEPT_DEF_RE = re.compile(
    r"^(?:\d+\.\s*)?[\"“']?([^\"”':;\n]{3,75}?)[\"”']?\s+là\s+(.+)$",
    re.DOTALL,
)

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
    Chunking & Dựng Đồ thị Pháp lý Đa tầng (4-Pillar Multi-Layer Legal Graph):
    1. Tầng Cha (Chapter / Section): Tổng hợp hồ sơ ngữ nghĩa (ParentTopicUnit) để tìm kiếm Top-Down & học liên kết liên văn bản.
    2. Tầng Điều (Article) & Chuỗi thứ tự lập pháp (:NEXT_ARTICLE): Nối các Điều liền kề trong cùng Mục/Chương để bắt cặp Quy tắc - Ngoại lệ.
    3. Tầng Khoản/Điểm (ClauseChunk): Kế thừa câu dẫn (Lead-in Inheritance) + Tiêm ngữ cảnh phân cấp (Contextual Header).
    4. Tầng Khái niệm chuẩn (:LegalConcept) & Tham chiếu chéo (REFERENCES / AMENDS / GUIDES / REPLACES).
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
            parent_topic_id = (
                current_section.node_id
                if current_section
                else (current_chapter.node_id if current_chapter else "")
            )

            article_clauses = self._split_article_into_clauses(
                doc_meta=doc_meta,
                chapter_title=current_chapter.title if current_chapter else "",
                section_title=current_section.title if current_section else "",
                parent_topic_id=parent_topic_id,
                article_id=article_id,
                article_heading=current_article_heading,
                article_lines=current_article_lines,
                start_order=clause_global_order,
            )
            clause_global_order += len(article_clauses)

            is_definition_article = (
                any(kw in current_article_heading.lower() for kw in ("giải thích từ ngữ", "giải thích thuật ngữ"))
                and len(article_clauses) >= 4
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

        # Fallback nếu văn bản ngắn không chia theo "Điều X"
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
                    parent_topic_id="",
                    article_id=fallback_article_id,
                    article_heading=doc_meta.title,
                    article_lines=clean_body.splitlines(),
                    start_order=0,
                )
            )

        # 3. Xây dựng Chuỗi thứ tự lập pháp (:Article)-[:NEXT_ARTICLE]->(:Article) trong cùng Mục/Chương
        next_article_edges = self._build_sequential_article_edges(doc_meta, articles)

        # 4. Xây dựng Hồ sơ Ngữ nghĩa cho các Tầng Cha (ParentTopicUnit cho Chương & Mục)
        parent_topics = self._build_parent_topic_units(doc_meta, chapters, sections, articles)

        # 5. Bóc tách Node Khái niệm Pháp lý (:LegalConcept) từ các Điều "Giải thích từ ngữ" & nối USES_CONCEPT
        concepts, concept_relations = self._extract_concepts_and_usages(doc_meta, articles, clauses)

        return ChunkingResult(
            document=doc_meta,
            chapters=chapters,
            sections=sections,
            parent_topics=parent_topics,
            articles=articles,
            clauses=clauses,
            concepts=concepts,
            concept_relations=concept_relations,
            next_article_edges=next_article_edges,
            relations=relations,
        )

    @staticmethod
    def _build_sequential_article_edges(
        doc_meta: LegalDocumentMetadata,
        articles: list[ArticleNode],
    ) -> list[SequentialArticleEdge]:
        """Nối các Điều đứng liền kề nhau trong cùng một Mục hoặc cùng một Chương."""
        edges: list[SequentialArticleEdge] = []
        for idx in range(len(articles) - 1):
            curr_art = articles[idx]
            next_art = articles[idx + 1]
            curr_scope = curr_art.section_id or curr_art.chapter_id or doc_meta.doc_id
            next_scope = next_art.section_id or next_art.chapter_id or doc_meta.doc_id
            if curr_scope == next_scope:
                edges.append(
                    SequentialArticleEdge(
                        from_article_id=curr_art.node_id,
                        to_article_id=next_art.node_id,
                        parent_scope_id=curr_scope,
                    )
                )
        return edges

    @staticmethod
    def _build_parent_topic_units(
        doc_meta: LegalDocumentMetadata,
        chapters: list[ChapterNode],
        sections: list[SectionNode],
        articles: list[ArticleNode],
    ) -> list[ParentTopicUnit]:
        """Tổng hợp nội dung bao quát cho từng Mục và từng Chương để tạo Vector tầng Cha."""
        chapter_map = {c.node_id: c for c in chapters}
        articles_by_section: dict[str, list[ArticleNode]] = defaultdict(list)
        articles_by_chapter: dict[str, list[ArticleNode]] = defaultdict(list)
        sections_by_chapter: dict[str, list[SectionNode]] = defaultdict(list)

        for sec in sections:
            if sec.chapter_id:
                sections_by_chapter[sec.chapter_id].append(sec)

        for art in articles:
            if art.section_id:
                articles_by_section[art.section_id].append(art)
            if art.chapter_id:
                articles_by_chapter[art.chapter_id].append(art)

        units: list[ParentTopicUnit] = []

        # 1. Tầng Mục (Section)
        for sec in sections:
            sec_arts = articles_by_section.get(sec.node_id, [])
            if not sec_arts:
                continue
            chap_title = chapter_map[sec.chapter_id].title if (sec.chapter_id and sec.chapter_id in chapter_map) else ""
            full_title = f"{chap_title} | {sec.title}" if chap_title else sec.title
            headings_bullet = "\n".join(f"- {a.heading}" for a in sec_arts[:30])
            summary = (
                f"Văn bản: {doc_meta.title} ({doc_meta.number})\n"
                f"Chế định / Mục: {full_title}\n"
                f"Bao gồm các điều quy định về:\n{headings_bullet}"
            )
            sec.summary_text = summary
            units.append(
                ParentTopicUnit(
                    node_id=sec.node_id,
                    qdrant_point_id=make_qdrant_uuid(f"parent:{sec.node_id}"),
                    node_label="Section",
                    doc_id=doc_meta.doc_id,
                    doc_number=doc_meta.number,
                    doc_title=doc_meta.title,
                    title=full_title,
                    summary_text=summary,
                    embedding_text=f"[{doc_meta.title} ({doc_meta.number}) | TỔNG QUAN MỤC: {full_title}]\n{headings_bullet}",
                    child_article_ids=[a.node_id for a in sec_arts],
                    status=doc_meta.expiration_date,
                )
            )

        # 2. Tầng Chương (Chapter)
        for chap in chapters:
            chap_arts = articles_by_chapter.get(chap.node_id, [])
            if not chap_arts:
                continue
            child_secs = sections_by_chapter.get(chap.node_id, [])
            sec_lines = (
                "Các mục trực thuộc: " + "; ".join(s.title for s in child_secs) + "\n"
                if child_secs
                else ""
            )
            headings_bullet = "\n".join(f"- {a.heading}" for a in chap_arts[:35])
            summary = (
                f"Văn bản: {doc_meta.title} ({doc_meta.number})\n"
                f"Chương: {chap.title}\n"
                f"{sec_lines}"
                f"Bao gồm các điều quy định về:\n{headings_bullet}"
            )
            chap.summary_text = summary
            units.append(
                ParentTopicUnit(
                    node_id=chap.node_id,
                    qdrant_point_id=make_qdrant_uuid(f"parent:{chap.node_id}"),
                    node_label="Chapter",
                    doc_id=doc_meta.doc_id,
                    doc_number=doc_meta.number,
                    doc_title=doc_meta.title,
                    title=chap.title,
                    summary_text=summary,
                    embedding_text=(
                        f"[{doc_meta.title} ({doc_meta.number}) | TỔNG QUAN CHƯƠNG: {chap.title}]\n"
                        f"{sec_lines}{headings_bullet}"
                    ),
                    child_article_ids=[a.node_id for a in chap_arts],
                    status=doc_meta.expiration_date,
                )
            )

        return units

    @staticmethod
    def _extract_concepts_and_usages(
        doc_meta: LegalDocumentMetadata,
        articles: list[ArticleNode],
        clauses: list[ClauseChunk],
    ) -> tuple[list[LegalConceptNode], list[ConceptRelation]]:
        """
        Tự động bóc tách các thuật ngữ pháp lý từ Điều 'Giải thích từ ngữ' (không tốn LLM)
        và nối cạnh USES_CONCEPT tới mọi Điều có sử dụng thuật ngữ đó.
        """
        def_article_ids = {
            a.node_id
            for a in articles
            if any(kw in a.heading.lower() for kw in ("giải thích từ ngữ", "giải thích thuật ngữ"))
        }
        if not def_article_ids:
            return [], []

        concepts_by_id: dict[str, LegalConceptNode] = {}
        relations: list[ConceptRelation] = []
        seen_rel: set[tuple[str, str, str]] = set()

        for cl in clauses:
            if cl.article_id not in def_article_ids:
                continue

            # Loại bỏ dòng dẫn mở đầu kiểu "Trong Bộ luật này, các từ ngữ dưới đây được hiểu như sau:"
            candidate_lines = [
                ln.strip()
                for ln in cl.raw_text.splitlines()
                if ln.strip() and not re.search(r"từ ngữ dưới đây được hiểu|giải thích như sau", ln, re.IGNORECASE)
            ]
            cleaned_clause = " ".join(candidate_lines).strip()
            m_def = CONCEPT_DEF_RE.match(cleaned_clause)
            if not m_def:
                continue

            term = m_def.group(1).strip().strip("\"'“”")
            definition_body = m_def.group(2).strip()

            # Lọc các cụm không phải tên thuật ngữ chuẩn
            if len(term) < 4 or len(term.split()) > 12:
                continue
            if re.match(r"^(trong\s+|các\s+từ|từ\s+ngữ|điều\s+\d+)", term, re.IGNORECASE):
                continue

            concept_id = f"CONCEPT:{slugify_identifier(term)}"
            full_def = f"{term} là {definition_body}"

            if concept_id not in concepts_by_id:
                concepts_by_id[concept_id] = LegalConceptNode(
                    concept_id=concept_id,
                    term=term,
                    definition=full_def,
                    defined_in_article_id=cl.article_id,
                    doc_id=doc_meta.doc_id,
                    doc_number=doc_meta.number,
                    doc_title=doc_meta.title,
                )

            rel_key = (cl.article_id, concept_id, "DEFINES_CONCEPT")
            if rel_key not in seen_rel:
                seen_rel.add(rel_key)
                relations.append(
                    ConceptRelation(
                        article_id=cl.article_id,
                        concept_id=concept_id,
                        relation_type="DEFINES_CONCEPT",
                    )
                )

        if not concepts_by_id:
            return [], []

        # Quét tất cả các Điều còn lại trong văn bản để gắn cạnh USES_CONCEPT
        compiled_terms = [
            (cid, node.term, re.compile(rf"(?<!\w){re.escape(node.term.lower())}(?!\w)"))
            for cid, node in concepts_by_id.items()
        ]

        for art in articles:
            if art.node_id in def_article_ids:
                continue
            lower_text = art.full_text.lower()
            for cid, _term, pattern in compiled_terms:
                if pattern.search(lower_text):
                    rel_key = (art.node_id, cid, "USES_CONCEPT")
                    if rel_key not in seen_rel:
                        seen_rel.add(rel_key)
                        relations.append(
                            ConceptRelation(
                                article_id=art.node_id,
                                concept_id=cid,
                                relation_type="USES_CONCEPT",
                            )
                        )

        return list(concepts_by_id.values()), relations

    def _build_contextual_embedding_text(
        self,
        doc_meta: LegalDocumentMetadata,
        chapter_title: str,
        section_title: str,
        article_heading: str,
        clause_label: str,
        raw_text: str,
    ) -> str:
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
        parent_topic_id: str,
        article_id: str,
        article_heading: str,
        article_lines: list[str],
        start_order: int,
    ) -> list[ClauseChunk]:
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

        if not raw_clauses:
            content_lines = intro_lines if intro_lines else [article_heading]
            raw_clauses.append(("0", content_lines))
            intro_lines = []
        elif intro_lines:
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

            if len(full_clause_text) <= self.max_clause_chars:
                order_counter += 1
                node_id = f"{article_id}:{base_id_suffix}"
                chunks.append(
                    ClauseChunk(
                        node_id=node_id,
                        qdrant_point_id=make_qdrant_uuid(node_id),
                        article_id=article_id,
                        parent_topic_id=parent_topic_id,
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
                            parent_topic_id=parent_topic_id,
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
                            parent_topic_id=parent_topic_id,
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
        relations: list[GraphRelation] = []
        external_spans: list[tuple[int, int]] = []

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

        lines = text.splitlines()
        body_only = "\n".join(lines[1:]) if len(lines) > 1 else ""
        masked_body = body_only
        for m_ext in EXTERNAL_ARTICLE_REF_RE.finditer(body_only):
            masked_body = masked_body.replace(m_ext.group(0), " ")

        masked_body = re.sub(
            r"Điều\s+\d+[a-zđ]?\s+(?:của\s+)?(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư)\s+(?!này\b)[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ]",
            " ",
            masked_body,
        )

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
