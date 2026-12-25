import re
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Optional
from uuid import uuid4

from databases.postgres_client import PostgresMetadataClient, get_postgres_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.models.schemas import TemplateRecord, TemplateVariable
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service
from src.services.enterprise_ingestion_service import EnterpriseIngestionService
from src.services.rewrite_service import slugify_identifier

JINJA_VAR_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")
BRACKET_VAR_RE = re.compile(r"\[([^\[\]\n]{2,50})\]")


def _infer_var_type(key_or_label: str) -> str:
    low = key_or_label.lower()
    if any(k in low for k in ("ngay", "date", "thang", "nam", "thoi_han")):
        return "date"
    if any(k in low for k in ("luong", "tien", "gia", "muc", "chi_phi", "salary", "amount")):
        return "currency"
    if any(k in low for k in ("so_", "tuoi", "count", "number")):
        return "number"
    if any(k in low for k in ("ly_do", "noi_dung", "mo_ta", "dieu_khoan")):
        return "multiline"
    return "text"


def _humanize_key(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()


class TemplateService:
    """
    Quản lý Kho 3 — Kho Template Văn bản Doanh nghiệp (.docx / .md / .txt):
    - Lưu file mẫu gốc tại storage/templates/
    - Tự động nhận diện các biến điền {{ten_bien}} hoặc [Tên biến]
    - Lưu schema biến vào PostgreSQL (JSONB) & index mô tả vào Qdrant 'template_catalog'
    """

    def __init__(
        self,
        postgres: Optional[PostgresMetadataClient] = None,
        qdrant: Optional[QdrantVectorClient] = None,
        embedder: Optional[HybridEmbeddingService] = None,
    ):
        self.settings = get_settings()
        self.postgres = postgres or get_postgres_client()
        self.qdrant = qdrant or get_qdrant_client()
        self.embedder = embedder or get_embedding_service()
        self.storage_dir = Path(self.settings.storage_dir) / "templates"
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def extract_variables_from_file(file_path: Path) -> list[TemplateVariable]:
        ext = file_path.suffix.lower()
        if ext == ".docx":
            blocks = EnterpriseIngestionService.parse_enterprise_file_to_blocks(file_path)
            raw_text = "\n".join(txt for _, txt in blocks)
        else:
            raw_text = file_path.read_text(encoding="utf-8-sig")

        variables: dict[str, TemplateVariable] = {}

        # 1. Cú pháp Jinja2 chuẩn cho docxtpl: {{ho_ten}}, {{muc_luong}}
        for m in JINJA_VAR_RE.finditer(raw_text):
            key = m.group(1).strip()
            if key not in variables:
                variables[key] = TemplateVariable(
                    key=key,
                    label=_humanize_key(key),
                    var_type=_infer_var_type(key),  # type: ignore[arg-type]
                    required=True,
                )

        # 2. Nếu chưa dùng Jinja2, tự bắt các khung gợi ý dạng [Họ và tên]
        if not variables:
            for m in BRACKET_VAR_RE.finditer(raw_text):
                raw_label = m.group(1).strip()
                key = slugify_identifier(raw_label).lower()
                if key and key not in variables:
                    variables[key] = TemplateVariable(
                        key=key,
                        label=raw_label,
                        var_type=_infer_var_type(raw_label),  # type: ignore[arg-type]
                        required=True,
                    )

        return list(variables.values())

    def upload_template(
        self,
        file_path: str | Path,
        name: str,
        category: str = "Hợp đồng",
        description: str = "",
        custom_variables: Optional[list[TemplateVariable]] = None,
    ) -> TemplateRecord:
        src = Path(file_path)
        if not src.exists():
            raise FileNotFoundError(f"Không tìm thấy file template: {src}")

        ext = src.suffix.lower()
        if ext not in {".docx", ".md", ".txt"}:
            raise ValueError("Template chỉ hỗ trợ định dạng .docx, .md hoặc .txt")

        tpl_id = f"TPL_{slugify_identifier(name)[:24]}_{uuid4().hex[:6].upper()}"
        dest_path = self.storage_dir / f"{tpl_id}{ext}"
        shutil.copy2(src, dest_path)

        variables = custom_variables if custom_variables is not None else self.extract_variables_from_file(dest_path)

        record = TemplateRecord(
            template_id=tpl_id,
            name=name.strip(),
            category=category.strip() or "Hợp đồng",
            description=description.strip() or f"Mẫu {category}: {name}",
            file_ext=ext,
            file_path=str(dest_path),
            variables_schema=variables,
        )

        self.postgres.upsert_template(record)

        catalog_text = f"[{record.category}] {record.name}. {record.description}. Các trường thông tin: " + ", ".join(
            v.label for v in record.variables_schema
        )
        d_vecs, s_vecs = self.embedder.encode_documents([catalog_text])
        self.qdrant.upsert_template_entry(record, d_vecs[0], s_vecs[0])

        return record

    def list_templates(self, category: Optional[str] = None) -> list[TemplateRecord]:
        return self.postgres.list_templates(category=category)

    def get_template(self, template_id: str) -> Optional[TemplateRecord]:
        return self.postgres.get_template(template_id)

    def delete_template(self, template_id: str) -> bool:
        tpl = self.postgres.get_template(template_id)
        try:
            self.qdrant.delete_template_vector(template_id)
        except Exception:
            pass
        deleted = self.postgres.delete_template(template_id)
        if tpl and tpl.file_path:
            Path(tpl.file_path).unlink(missing_ok=True)
        return deleted


@lru_cache
def get_template_service() -> TemplateService:
    return TemplateService()
