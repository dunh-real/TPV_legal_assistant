import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.postgres_client import PostgresMetadataClient, get_postgres_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.models.schemas import (
    EnterpriseClauseChunk,
    EnterpriseDocMetadata,
    EnterpriseIngestResponse,
    EnterpriseSectionNode,
)
from src.services.chunking_service import make_qdrant_uuid
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service
from src.services.rewrite_service import slugify_identifier

SECTION_HEADING_RE = re.compile(
    r"^(?:#{1,3}\s+(.+)|(?:CHƯƠNG|PHẦN|MỤC|ĐIỀU)\s+[\dIVXLCDM]+[a-zđ]?[\.:]?\s*.*|\d+(?:\.\d+){0,2}\.\s+[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ].*)$"
)


class EnterpriseIngestionService:
    """
    Quản lý Kho 2 — Tài liệu Doanh nghiệp (Nội quy, Quy chế, SOP, Sổ tay nhân viên, Hợp đồng mẫu):
    - Lưu file gốc tại storage/enterprise_docs/
    - Lưu metadata hành chính vào PostgreSQL
    - Tách Parent–Child giữ nguyên cấu trúc đề mục & bảng biểu -> lưu Graph (:EnterpriseDoc) vào Neo4j
      và Hybrid Vectors vào Qdrant collection 'enterprise_documents'.
    """

    def __init__(
        self,
        postgres: Optional[PostgresMetadataClient] = None,
        neo4j: Optional[Neo4jGraphClient] = None,
        qdrant: Optional[QdrantVectorClient] = None,
        embedder: Optional[HybridEmbeddingService] = None,
    ):
        self.settings = get_settings()
        self.postgres = postgres or get_postgres_client()
        self.neo4j = neo4j or get_neo4j_client()
        self.qdrant = qdrant or get_qdrant_client()
        self.embedder = embedder or get_embedding_service()
        self.storage_dir = Path(self.settings.storage_dir) / "enterprise_docs"
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def parse_enterprise_file_to_blocks(file_path: Path) -> list[tuple[str, str]]:
        """
        Đọc file doanh nghiệp trả về danh sách (block_type, content):
        - 'heading': Tiêu đề mục / điều
        - 'table': Bảng Markdown hoàn chỉnh (không bị cắt vụn)
        - 'paragraph': Đoạn văn bản thường
        """
        ext = file_path.suffix.lower()
        blocks: list[tuple[str, str]] = []

        if ext == ".docx":
            from docx import Document
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph

            doc = Document(str(file_path))
            for child in doc.element.body:
                if isinstance(child, CT_P):
                    para = Paragraph(child, doc)
                    text = para.text.strip()
                    if not text:
                        continue
                    style_name = (para.style.name or "").lower() if para.style else ""
                    is_heading = style_name.startswith("heading") or bool(SECTION_HEADING_RE.match(text))
                    blocks.append(("heading" if is_heading else "paragraph", text.lstrip("# ").strip()))
                elif isinstance(child, CT_Tbl):
                    table = Table(child, doc)
                    md_rows: list[str] = []
                    for r_idx, row in enumerate(table.rows):
                        cells = [c.text.replace("\n", " ").strip() for c in row.cells]
                        if not any(cells):
                            continue
                        md_rows.append("| " + " | ".join(cells) + " |")
                        if r_idx == 0:
                            md_rows.append("| " + " | ".join("---" for _ in cells) + " |")
                    if md_rows:
                        blocks.append(("table", "\n".join(md_rows)))
            return blocks

        if ext == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(file_path))
            raw_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif ext in {".txt", ".md"}:
            raw_text = file_path.read_text(encoding="utf-8-sig")
        else:
            raise ValueError(f"Định dạng '{ext}' chưa được hỗ trợ cho tài liệu doanh nghiệp.")

        for line in raw_text.replace("\r\n", "\n").splitlines():
            s = line.strip()
            if not s:
                continue
            if SECTION_HEADING_RE.match(s) and len(s) <= 180:
                blocks.append(("heading", s.lstrip("# ").strip()))
            else:
                blocks.append(("paragraph", s))

        return blocks

    def chunk_enterprise_blocks(
        self,
        doc_meta: EnterpriseDocMetadata,
        blocks: list[tuple[str, str]],
        max_clause_chars: int = 850,
    ) -> tuple[list[EnterpriseSectionNode], list[EnterpriseClauseChunk]]:
        sections: list[EnterpriseSectionNode] = []
        clauses: list[EnterpriseClauseChunk] = []

        current_title = doc_meta.title
        current_items: list[tuple[str, str]] = []
        sec_order = 0
        clause_order = 0

        def flush_section() -> None:
            nonlocal sec_order, clause_order
            if not current_items and sec_order > 0:
                return
            sec_order += 1
            sec_id = f"{doc_meta.doc_id}:SEC_{sec_order}"
            full_text = f"## {current_title}\n" + "\n\n".join(txt for _, txt in current_items)
            summary = f"[{doc_meta.title} ({doc_meta.category} - {doc_meta.department}) | {current_title}]\n" + full_text[:500]
            sections.append(
                EnterpriseSectionNode(
                    node_id=sec_id,
                    doc_id=doc_meta.doc_id,
                    title=current_title,
                    summary_text=summary,
                    full_text=full_text.strip(),
                    order=sec_order,
                )
            )

            # Tách child chunks: bảng biểu giữ nguyên 1 chunk, văn bản gom đến max_clause_chars
            buf: list[str] = []
            buf_len = 0

            def emit_clause(text_val: str) -> None:
                nonlocal clause_order
                clean = text_val.strip()
                if not clean:
                    return
                clause_order += 1
                cid = f"{sec_id}:CL_{clause_order}"
                header = f"[{doc_meta.title} ({doc_meta.doc_code or doc_meta.doc_id}) | {doc_meta.category} | {doc_meta.department} | {current_title}]"
                clauses.append(
                    EnterpriseClauseChunk(
                        node_id=cid,
                        qdrant_point_id=make_qdrant_uuid(f"ent:{cid}"),
                        section_id=sec_id,
                        doc_id=doc_meta.doc_id,
                        doc_title=doc_meta.title,
                        doc_code=doc_meta.doc_code,
                        category=doc_meta.category,
                        department=doc_meta.department,
                        section_title=current_title,
                        raw_text=clean,
                        embedding_text=f"{header}\n{clean}",
                        status=doc_meta.status,
                        order=clause_order,
                    )
                )

            for b_type, b_text in current_items:
                if b_type == "table":
                    if buf:
                        emit_clause("\n".join(buf))
                        buf, buf_len = [], 0
                    emit_clause(b_text)
                else:
                    if buf and buf_len + len(b_text) + 1 > max_clause_chars:
                        emit_clause("\n".join(buf))
                        buf, buf_len = [b_text], len(b_text)
                    else:
                        buf.append(b_text)
                        buf_len += len(b_text) + 1

            if buf:
                emit_clause("\n".join(buf))

        for b_type, b_text in blocks:
            if b_type == "heading":
                if current_items:
                    flush_section()
                    current_items = []
                current_title = b_text
            else:
                current_items.append((b_type, b_text))

        if current_items or not sections:
            flush_section()

        return sections, clauses

    def ingest_file(
        self,
        file_path: str | Path,
        title: Optional[str] = None,
        doc_code: str = "",
        category: str = "Quy chế nội bộ",
        department: str = "Toàn công ty",
        version: str = "1.0",
        effective_date: str = "",
        supersedes_doc_ids: Optional[list[str]] = None,
        amends_doc_ids: Optional[list[str]] = None,
    ) -> EnterpriseIngestResponse:
        src_path = Path(file_path)
        if not src_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file: {src_path}")

        resolved_title = (title or src_path.stem).strip()
        raw_id_seed = f"{doc_code or resolved_title}_{version}"
        doc_id = f"ENT_{slugify_identifier(raw_id_seed)}"

        dest_path = self.storage_dir / f"{doc_id}{src_path.suffix.lower()}"
        if src_path.resolve() != dest_path.resolve():
            shutil.copy2(src_path, dest_path)

        doc_meta = EnterpriseDocMetadata(
            doc_id=doc_id,
            title=resolved_title,
            doc_code=doc_code.strip(),
            category=category.strip() or "Quy chế nội bộ",
            department=department.strip() or "Toàn công ty",
            version=version.strip() or "1.0",
            effective_date=effective_date.strip(),
            status="Đang có hiệu lực",
            supersedes_doc_ids=[s.strip() for s in (supersedes_doc_ids or []) if s.strip()],
            amends_doc_ids=[a.strip() for a in (amends_doc_ids or []) if a.strip()],
            file_path=str(dest_path),
        )

        blocks = self.parse_enterprise_file_to_blocks(dest_path)
        sections, clauses = self.chunk_enterprise_blocks(doc_meta, blocks)
        doc_meta.sections_count = len(sections)
        doc_meta.clauses_count = len(clauses)

        # 1. Lưu Metadata vào PostgreSQL
        self.postgres.upsert_enterprise_doc(doc_meta)

        # 2. Lưu Graph (:EnterpriseDoc -> :EnterpriseSection -> :EnterpriseClause + SUPERSEDES/AMENDS) vào Neo4j
        self.neo4j.upsert_enterprise_document(doc_meta, sections, clauses)

        # 3. Lưu Hybrid Vectors (Section + Clause) vào Qdrant collection 'enterprise_documents'
        sec_texts = [s.summary_text for s in sections]
        sec_dense, sec_sparse = self.embedder.encode_documents(sec_texts)
        cl_texts = [c.embedding_text for c in clauses]
        cl_dense, cl_sparse = self.embedder.encode_documents(cl_texts)

        self.qdrant.upsert_enterprise_data(
            sections=sections,
            section_dense=sec_dense,
            section_sparse=sec_sparse,
            clauses=clauses,
            clause_dense=cl_dense,
            clause_sparse=cl_sparse,
            doc_meta_dict=doc_meta.model_dump(),
        )

        return EnterpriseIngestResponse(
            doc_id=doc_meta.doc_id,
            title=doc_meta.title,
            doc_code=doc_meta.doc_code,
            category=doc_meta.category,
            department=doc_meta.department,
            version=doc_meta.version,
            status=doc_meta.status,
            sections_count=len(sections),
            clauses_count=len(clauses),
            superseded_docs=doc_meta.supersedes_doc_ids,
            source_file=src_path.name,
        )

    def delete_document(self, doc_id: str) -> bool:
        doc = self.postgres.get_enterprise_doc(doc_id)
        self.qdrant.delete_enterprise_doc_vectors(doc_id)
        self.neo4j.delete_enterprise_document(doc_id)
        deleted = self.postgres.delete_enterprise_doc(doc_id)
        if doc and doc.file_path:
            p = Path(doc.file_path)
            if p.exists():
                p.unlink(missing_ok=True)
        return deleted


@lru_cache
def get_enterprise_ingestion_service() -> EnterpriseIngestionService:
    return EnterpriseIngestionService()
