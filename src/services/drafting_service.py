import re
from functools import lru_cache
from pathlib import Path
from typing import Optional
from uuid import uuid4

from docxtpl import DocxTemplate

from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.core.generator import LegalAnswerGenerator, get_generator
from src.core.multi_source_retriever import MultiSourceRetriever, get_multi_source_retriever
from src.core.query_processor import extract_json_object
from src.models.schemas import DraftFromTemplateResponse, TemplateRecord, TemplateVariable
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service
from src.services.enterprise_ingestion_service import EnterpriseIngestionService
from src.services.template_service import TemplateService, get_template_service


class DraftingService:
    """
    Tính năng C — AI Soạn thảo Văn bản theo Template:
    1. Chọn template (trực tiếp theo template_id hoặc AI tìm mẫu phù hợp nhất từ Qdrant 'template_catalog').
    2. Dùng LLM trích xuất các giá trị biến từ mô tả tự do của người dùng.
    3. Kiểm tra nhanh tuân thủ pháp luật trước khi xuất (nếu bật).
    4. Render bằng docxtpl để giữ nguyên 100% font, bảng, logo, header/footer, khung chữ ký gốc.
    """

    def __init__(
        self,
        template_service: Optional[TemplateService] = None,
        qdrant: Optional[QdrantVectorClient] = None,
        embedder: Optional[HybridEmbeddingService] = None,
        generator: Optional[LegalAnswerGenerator] = None,
        multi_retriever: Optional[MultiSourceRetriever] = None,
    ):
        self.settings = get_settings()
        self.template_service = template_service or get_template_service()
        self.qdrant = qdrant or get_qdrant_client()
        self.embedder = embedder or get_embedding_service()
        self.generator = generator or get_generator()
        self.multi_retriever = multi_retriever or get_multi_source_retriever()
        self.drafts_dir = Path(self.settings.storage_dir) / "drafts"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)

    def _select_template(self, user_prompt: str, template_id: Optional[str]) -> TemplateRecord:
        if template_id:
            tpl = self.template_service.get_template(template_id)
            if not tpl:
                raise FileNotFoundError(f"Không tìm thấy template_id='{template_id}'")
            return tpl

        d_vec, s_vec = self.embedder.encode_query(user_prompt)
        hits = self.qdrant.search_templates(d_vec, s_vec, top_k=1)
        if hits:
            tpl = self.template_service.get_template(str(hits[0].get("template_id") or ""))
            if tpl:
                return tpl

        all_tpls = self.template_service.list_templates()
        if not all_tpls:
            raise ValueError("Kho Template hiện đang trống. Vui lòng tải lên ít nhất 1 mẫu văn bản trước.")
        return all_tpls[0]

    def _extract_variables_from_prompt(
        self,
        user_prompt: str,
        schema: list[TemplateVariable],
        explicit_vars: dict[str, str],
    ) -> dict[str, str]:
        merged: dict[str, str] = {}
        for var in schema:
            if var.key in explicit_vars and str(explicit_vars[var.key]).strip():
                merged[var.key] = str(explicit_vars[var.key]).strip()
            elif var.default_value:
                merged[var.key] = var.default_value

        missing_keys = [v for v in schema if v.key not in merged]
        if not missing_keys or not user_prompt.strip():
            return merged

        schema_desc = "\n".join(
            f'- "{v.key}" ({v.label}, kiểu {v.var_type})' for v in missing_keys
        )
        sys_prompt = """Bạn là trợ lý bóc tách thông tin để điền vào mẫu văn bản.
Hãy đọc yêu cầu của người dùng và trích xuất các giá trị tương ứng vào DUY NHẤT một JSON object theo đúng các key được liệt kê.
Nếu thông tin nào người dùng KHÔNG cung cấp trong yêu cầu, hãy đặt giá trị là "" (chuỗi rỗng), tuyệt đối không tự bịa số liệu/họ tên."""

        user_msg = f"[CÁC TRƯỜNG CẦN TRÍCH XUẤT]\n{schema_desc}\n\n[YÊU CẦU CỦA NGƯỜI DÙNG]\n{user_prompt}"
        try:
            msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
            raw = (
                self.generator._generate_openai_compatible(msgs)
                if self.settings.llm_provider == "openai_compatible"
                else self.generator._generate_ollama(msgs)
            )
            parsed = extract_json_object(raw) or {}
            for v in missing_keys:
                val = parsed.get(v.key)
                if val is not None and str(val).strip():
                    merged[v.key] = str(val).strip()
        except Exception:
            pass

        return merged

    def _quick_compliance_check(self, template: TemplateRecord, preview_text: str) -> list[str]:
        try:
            _, legal_ctxs = self.multi_retriever.legal_retriever.retrieve(
                query=f"{template.name} {preview_text[:450]}",
                top_k=3,
                expand_graph=True,
                use_router=False,
            )
            if not legal_ctxs:
                return []

            legal_str = self.generator.format_legal_dossier(legal_ctxs)
            sys_prompt = """Kiểm tra nhanh văn bản vừa soạn có dấu hiệu vi phạm hoặc thiếu điều kiện bắt buộc nào theo [CĂN CỨ PHÁP LUẬT] không.
Trả về JSON: {"warnings": ["<cảnh báo ngắn gọn kèm điều luật>"]}. Nếu hợp lệ, trả về {"warnings": []}."""
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"[CĂN CỨ PHÁP LUẬT]\n{legal_str}\n\n[VĂN BẢN ĐÃ ĐIỀN]\n{preview_text[:2500]}"},
            ]
            raw = (
                self.generator._generate_openai_compatible(msgs)
                if self.settings.llm_provider == "openai_compatible"
                else self.generator._generate_ollama(msgs)
            )
            parsed = extract_json_object(raw) or {}
            return [str(w) for w in (parsed.get("warnings") or []) if str(w).strip()][:5]
        except Exception:
            return []

    def draft_document(
        self,
        user_prompt: str,
        template_id: Optional[str] = None,
        explicit_variables: Optional[dict[str, str]] = None,
        run_compliance_check: bool = True,
    ) -> DraftFromTemplateResponse:
        tpl = self._select_template(user_prompt, template_id)
        extracted = self._extract_variables_from_prompt(
            user_prompt=user_prompt,
            schema=tpl.variables_schema,
            explicit_vars=explicit_variables or {},
        )

        missing_required = [
            v for v in tpl.variables_schema if v.required and not str(extracted.get(v.key, "")).strip()
        ]
        draft_id = f"DRAFT_{uuid4().hex[:10].upper()}"

        # Nếu thiếu thông tin bắt buộc -> trả về danh sách trường cần hỏi thêm
        if missing_required:
            return DraftFromTemplateResponse(
                draft_id=draft_id,
                template_id=tpl.template_id,
                template_name=tpl.name,
                status="NEEDS_MORE_INFO",
                extracted_variables=extracted,
                missing_required_variables=missing_required,
                compliance_warnings=[],
                preview_text="",
                download_url="",
            )

        tpl_path = Path(tpl.file_path)
        if not tpl_path.exists():
            raise FileNotFoundError(f"File mẫu gốc không tồn tại trên ổ cứng: {tpl_path}")

        render_context = {v.key: extracted.get(v.key, "") for v in tpl.variables_schema}
        render_context.update(extracted)

        if tpl.file_ext == ".docx":
            out_path = self.drafts_dir / f"{draft_id}.docx"
            doc_tpl = DocxTemplate(str(tpl_path))
            doc_tpl.render(render_context)
            doc_tpl.save(str(out_path))
            blocks = EnterpriseIngestionService.parse_enterprise_file_to_blocks(out_path)
            preview_text = "\n".join(txt for _, txt in blocks)
        else:
            raw_tpl = tpl_path.read_text(encoding="utf-8-sig")
            rendered_txt = raw_tpl
            for k, val in render_context.items():
                rendered_txt = re.sub(r"\{\{\s*" + re.escape(k) + r"\s*\}\}", str(val), rendered_txt)
            # Xuất ra file .docx sạch sẽ cho người dùng tải về
            from docx import Document

            out_path = self.drafts_dir / f"{draft_id}.docx"
            out_doc = Document()
            for line in rendered_txt.splitlines():
                out_doc.add_paragraph(line)
            out_doc.save(str(out_path))
            preview_text = rendered_txt

        warnings = self._quick_compliance_check(tpl, preview_text) if run_compliance_check else []

        return DraftFromTemplateResponse(
            draft_id=draft_id,
            template_id=tpl.template_id,
            template_name=tpl.name,
            status="READY",
            extracted_variables=extracted,
            missing_required_variables=[],
            compliance_warnings=warnings,
            preview_text=preview_text,
            download_url=f"/api/v1/draft/download/{draft_id}",
        )

    def get_draft_file_path(self, draft_id: str) -> Optional[Path]:
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "", draft_id)
        candidate = self.drafts_dir / f"{safe_id}.docx"
        return candidate if candidate.exists() else None


@lru_cache
def get_drafting_service() -> DraftingService:
    return DraftingService()
