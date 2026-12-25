import json
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Iterator, Optional

import psycopg
from psycopg.rows import dict_row

from src.core.config import get_settings
from src.models.schemas import (
    CorporateStyleProfile,
    DocumentReviewResponse,
    EnterpriseDocMetadata,
    TemplateRecord,
    TemplateVariable,
)


class PostgresMetadataClient:
    """
    Quản lý Metadata hành chính & nghiệp vụ trên PostgreSQL:
    - enterprise_docs: Danh mục tài liệu doanh nghiệp (version, phòng ban, hiệu lực, file gốc)
    - templates: Kho mẫu văn bản & JSONB schema biến điền
    - review_history: Lịch sử rà soát & audit văn bản doanh nghiệp
    - style_profiles: Bộ quy chuẩn format văn bản của doanh nghiệp (và preset NĐ 30/2020)
    """

    def __init__(self, dsn: Optional[str] = None):
        settings = get_settings()
        self.dsn = dsn or settings.postgres_dsn
        self._schema_ready = False

    def close(self) -> None:
        pass

    @contextmanager
    def _connect(self) -> Iterator[psycopg.Connection[Any]]:
        conn = psycopg.connect(self.dsn, row_factory=dict_row)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ping(self) -> bool:
        try:
            with self._connect() as conn:
                conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    def ensure_schema(self) -> None:
        if self._schema_ready:
            return

        ddl_statements = [
            """
            CREATE TABLE IF NOT EXISTS enterprise_docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                doc_code TEXT DEFAULT '',
                category TEXT DEFAULT 'Quy chế nội bộ',
                department TEXT DEFAULT 'Toàn công ty',
                version TEXT DEFAULT '1.0',
                effective_date TEXT DEFAULT '',
                status TEXT DEFAULT 'Đang có hiệu lực',
                supersedes_doc_ids JSONB DEFAULT '[]'::jsonb,
                amends_doc_ids JSONB DEFAULT '[]'::jsonb,
                file_path TEXT DEFAULT '',
                sections_count INTEGER DEFAULT 0,
                clauses_count INTEGER DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS templates (
                template_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT DEFAULT 'Hợp đồng',
                description TEXT DEFAULT '',
                file_ext TEXT DEFAULT '.docx',
                file_path TEXT NOT NULL,
                variables_schema JSONB DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS review_history (
                review_id TEXT PRIMARY KEY,
                files_count INTEGER NOT NULL,
                overall_risk_level TEXT DEFAULT 'LOW',
                report_json JSONB NOT NULL,
                created_at TIMESTAMPTZ DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS style_profiles (
                profile_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                config_json JSONB NOT NULL,
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                knowledge_scope TEXT DEFAULT 'auto',
                messages_json JSONB DEFAULT '[]'::jsonb,
                created_at TIMESTAMPTZ DEFAULT NOW(),
                updated_at TIMESTAMPTZ DEFAULT NOW()
            )
            """,
        ]
        with self._connect() as conn:
            for ddl in ddl_statements:
                conn.execute(ddl)

        self._seed_default_style_profiles()
        self._schema_ready = True

    def _seed_default_style_profiles(self) -> None:
        default_corporate = CorporateStyleProfile()
        nd30_preset = CorporateStyleProfile(
            profile_id="nd30_2020_preset",
            name="Nghị định 30/2020/NĐ-CP (Công văn / Văn bản hành chính)",
            allowed_fonts=["Times New Roman"],
            primary_font="Times New Roman",
            body_font_size_pt=13.5,
            size_tolerance_pt=1.0,
            min_line_spacing=1.0,
            max_line_spacing=1.5,
            require_national_header=True,
            require_company_header_or_party_info=True,
            require_signature_block=True,
        )
        with self._connect() as conn:
            for prof in (default_corporate, nd30_preset):
                conn.execute(
                    """
                    INSERT INTO style_profiles (profile_id, name, config_json)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (profile_id) DO NOTHING
                    """,
                    (prof.profile_id, prof.name, prof.model_dump_json()),
                )

    # --- Enterprise Documents CRUD ---

    def upsert_enterprise_doc(self, doc: EnterpriseDocMetadata) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO enterprise_docs (
                    doc_id, title, doc_code, category, department, version,
                    effective_date, status, supersedes_doc_ids, amends_doc_ids,
                    file_path, sections_count, clauses_count
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    doc_code = EXCLUDED.doc_code,
                    category = EXCLUDED.category,
                    department = EXCLUDED.department,
                    version = EXCLUDED.version,
                    effective_date = EXCLUDED.effective_date,
                    status = EXCLUDED.status,
                    supersedes_doc_ids = EXCLUDED.supersedes_doc_ids,
                    amends_doc_ids = EXCLUDED.amends_doc_ids,
                    file_path = EXCLUDED.file_path,
                    sections_count = EXCLUDED.sections_count,
                    clauses_count = EXCLUDED.clauses_count,
                    updated_at = NOW()
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.doc_code,
                    doc.category,
                    doc.department,
                    doc.version,
                    doc.effective_date,
                    doc.status,
                    json.dumps(doc.supersedes_doc_ids, ensure_ascii=False),
                    json.dumps(doc.amends_doc_ids, ensure_ascii=False),
                    doc.file_path,
                    doc.sections_count,
                    doc.clauses_count,
                ),
            )
            if doc.supersedes_doc_ids:
                conn.execute(
                    """
                    UPDATE enterprise_docs
                    SET status = 'Hết hiệu lực (Đã bị thay thế)', updated_at = NOW()
                    WHERE doc_id = ANY(%s) OR doc_code = ANY(%s)
                    """,
                    (doc.supersedes_doc_ids, doc.supersedes_doc_ids),
                )

    def list_enterprise_docs(self, category: Optional[str] = None) -> list[EnterpriseDocMetadata]:
        self.ensure_schema()
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM enterprise_docs WHERE category = %s ORDER BY updated_at DESC",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM enterprise_docs ORDER BY updated_at DESC").fetchall()

        return [
            EnterpriseDocMetadata(
                doc_id=r["doc_id"],
                title=r["title"],
                doc_code=r["doc_code"] or "",
                category=r["category"] or "",
                department=r["department"] or "",
                version=r["version"] or "1.0",
                effective_date=r["effective_date"] or "",
                status=r["status"] or "Đang có hiệu lực",
                supersedes_doc_ids=list(r["supersedes_doc_ids"] or []),
                amends_doc_ids=list(r["amends_doc_ids"] or []),
                file_path=r["file_path"] or "",
                sections_count=int(r["sections_count"] or 0),
                clauses_count=int(r["clauses_count"] or 0),
                created_at=str(r["created_at"] or ""),
            )
            for r in rows
        ]

    def get_enterprise_doc(self, doc_id: str) -> Optional[EnterpriseDocMetadata]:
        self.ensure_schema()
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM enterprise_docs WHERE doc_id = %s", (doc_id,)).fetchone()
        if not r:
            return None
        return EnterpriseDocMetadata(
            doc_id=r["doc_id"],
            title=r["title"],
            doc_code=r["doc_code"] or "",
            category=r["category"] or "",
            department=r["department"] or "",
            version=r["version"] or "1.0",
            effective_date=r["effective_date"] or "",
            status=r["status"] or "Đang có hiệu lực",
            supersedes_doc_ids=list(r["supersedes_doc_ids"] or []),
            amends_doc_ids=list(r["amends_doc_ids"] or []),
            file_path=r["file_path"] or "",
            sections_count=int(r["sections_count"] or 0),
            clauses_count=int(r["clauses_count"] or 0),
            created_at=str(r["created_at"] or ""),
        )

    def delete_enterprise_doc(self, doc_id: str) -> bool:
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM enterprise_docs WHERE doc_id = %s", (doc_id,))
            return cur.rowcount > 0

    # --- Templates CRUD ---

    def upsert_template(self, tpl: TemplateRecord) -> None:
        self.ensure_schema()
        schema_json = json.dumps([v.model_dump() for v in tpl.variables_schema], ensure_ascii=False)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO templates (template_id, name, category, description, file_ext, file_path, variables_schema)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (template_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    category = EXCLUDED.category,
                    description = EXCLUDED.description,
                    file_ext = EXCLUDED.file_ext,
                    file_path = EXCLUDED.file_path,
                    variables_schema = EXCLUDED.variables_schema,
                    updated_at = NOW()
                """,
                (
                    tpl.template_id,
                    tpl.name,
                    tpl.category,
                    tpl.description,
                    tpl.file_ext,
                    tpl.file_path,
                    schema_json,
                ),
            )

    def list_templates(self, category: Optional[str] = None) -> list[TemplateRecord]:
        self.ensure_schema()
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM templates WHERE category = %s ORDER BY updated_at DESC",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM templates ORDER BY updated_at DESC").fetchall()

        return [
            TemplateRecord(
                template_id=r["template_id"],
                name=r["name"],
                category=r["category"] or "Hợp đồng",
                description=r["description"] or "",
                file_ext=r["file_ext"] or ".docx",
                file_path=r["file_path"] or "",
                variables_schema=[TemplateVariable(**v) for v in (r["variables_schema"] or [])],
                created_at=str(r["created_at"] or ""),
            )
            for r in rows
        ]

    def get_template(self, template_id: str) -> Optional[TemplateRecord]:
        self.ensure_schema()
        with self._connect() as conn:
            r = conn.execute("SELECT * FROM templates WHERE template_id = %s", (template_id,)).fetchone()
        if not r:
            return None
        return TemplateRecord(
            template_id=r["template_id"],
            name=r["name"],
            category=r["category"] or "Hợp đồng",
            description=r["description"] or "",
            file_ext=r["file_ext"] or ".docx",
            file_path=r["file_path"] or "",
            variables_schema=[TemplateVariable(**v) for v in (r["variables_schema"] or [])],
            created_at=str(r["created_at"] or ""),
        )

    def delete_template(self, template_id: str) -> bool:
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM templates WHERE template_id = %s", (template_id,))
            return cur.rowcount > 0

    # --- Review History & Style Profiles ---

    def save_review_report(self, report: DocumentReviewResponse) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO review_history (review_id, files_count, overall_risk_level, report_json)
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (review_id) DO UPDATE SET
                    files_count = EXCLUDED.files_count,
                    overall_risk_level = EXCLUDED.overall_risk_level,
                    report_json = EXCLUDED.report_json
                """,
                (
                    report.review_id,
                    report.files_count,
                    report.overall_risk_level,
                    report.model_dump_json(),
                ),
            )

    def list_review_history(self, limit: int = 20) -> list[dict[str, Any]]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT review_id, files_count, overall_risk_level, created_at,
                       report_json->'file_results' AS file_results
                FROM review_history
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()

        summaries: list[dict[str, Any]] = []
        for r in rows:
            files = [f.get("filename", "") for f in (r["file_results"] or [])]
            summaries.append(
                {
                    "review_id": r["review_id"],
                    "files_count": r["files_count"],
                    "filenames": files,
                    "overall_risk_level": r["overall_risk_level"],
                    "created_at": str(r["created_at"]),
                }
            )
        return summaries

    def get_review_report(self, review_id: str) -> Optional[DocumentReviewResponse]:
        self.ensure_schema()
        with self._connect() as conn:
            r = conn.execute("SELECT report_json FROM review_history WHERE review_id = %s", (review_id,)).fetchone()
        if not r:
            return None
        return DocumentReviewResponse(**r["report_json"])

    def get_style_profile(self, profile_id: str = "corporate_default") -> CorporateStyleProfile:
        self.ensure_schema()
        with self._connect() as conn:
            r = conn.execute("SELECT config_json FROM style_profiles WHERE profile_id = %s", (profile_id,)).fetchone()
        if not r:
            return CorporateStyleProfile()
        return CorporateStyleProfile(**r["config_json"])

    def list_style_profiles(self) -> list[CorporateStyleProfile]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute("SELECT config_json FROM style_profiles ORDER BY profile_id").fetchall()
        return [CorporateStyleProfile(**r["config_json"]) for r in rows]

    def upsert_style_profile(self, profile: CorporateStyleProfile) -> None:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO style_profiles (profile_id, name, config_json, updated_at)
                VALUES (%s, %s, %s::jsonb, NOW())
                ON CONFLICT (profile_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    config_json = EXCLUDED.config_json,
                    updated_at = NOW()
                """,
                (profile.profile_id, profile.name, profile.model_dump_json()),
            )

    # --- Chat Sessions Management ---

    def list_chat_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        self.ensure_schema()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, title, knowledge_scope,
                       jsonb_array_length(messages_json) AS message_count,
                       updated_at
                FROM chat_sessions
                ORDER BY updated_at DESC
                LIMIT %s
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "knowledge_scope": r["knowledge_scope"],
                "message_count": int(r["message_count"] or 0),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def get_chat_session(self, session_id: str) -> Optional[dict[str, Any]]:
        self.ensure_schema()
        with self._connect() as conn:
            r = conn.execute(
                "SELECT session_id, title, knowledge_scope, messages_json, updated_at FROM chat_sessions WHERE session_id = %s",
                (session_id,),
            ).fetchone()
        if not r:
            return None
        return {
            "session_id": r["session_id"],
            "title": r["title"],
            "knowledge_scope": r["knowledge_scope"],
            "messages": list(r["messages_json"] or []),
            "updated_at": str(r["updated_at"]),
        }

    def upsert_chat_session(
        self,
        session_id: str,
        title: str,
        knowledge_scope: str,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        self.ensure_schema()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (session_id, title, knowledge_scope, messages_json, updated_at)
                VALUES (%s, %s, %s, %s::jsonb, NOW())
                ON CONFLICT (session_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    knowledge_scope = EXCLUDED.knowledge_scope,
                    messages_json = EXCLUDED.messages_json,
                    updated_at = NOW()
                """,
                (session_id, title[:120], knowledge_scope, json.dumps(messages, ensure_ascii=False)),
            )
        return {
            "session_id": session_id,
            "title": title[:120],
            "knowledge_scope": knowledge_scope,
            "message_count": len(messages),
        }

    def rename_chat_session(self, session_id: str, title: str) -> bool:
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE chat_sessions SET title = %s, updated_at = NOW() WHERE session_id = %s",
                (title[:120], session_id),
            )
            return cur.rowcount > 0

    def delete_chat_session(self, session_id: str) -> bool:
        self.ensure_schema()
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM chat_sessions WHERE session_id = %s", (session_id,))
            return cur.rowcount > 0


@lru_cache
def get_postgres_client() -> PostgresMetadataClient:
    return PostgresMetadataClient()
