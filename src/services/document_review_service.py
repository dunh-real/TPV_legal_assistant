import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

from databases.postgres_client import PostgresMetadataClient, get_postgres_client
from src.core.config import get_settings
from src.core.generator import LegalAnswerGenerator, get_generator
from src.core.multi_source_retriever import MultiSourceRetriever, get_multi_source_retriever
from src.core.query_processor import extract_json_object, strip_reasoning_trace
from src.models.schemas import (
    ConflictFinding,
    DocumentReviewResponse,
    SingleFileReviewResult,
    TextReviewFinding,
)
from src.services.enterprise_ingestion_service import EnterpriseIngestionService
from src.services.format_checker import RuleEngine
from src.services.rule_loader import RuleLoader
from src.services.spell_mechanic_checker import MechanicalSpellChecker


def _tim_span(full_text: str, quote: str) -> tuple[int, int]:
    """
    Tìm vị trí nguyên văn (start, end) của 'quote' trong 'full_text',
    hỗ trợ chuẩn hóa khoảng trắng/xuống dòng để không bị lệch do LLM format lại khoảng trắng.
    Trả về (-1, -1) nếu không tìm thấy (phát hiện bịa đặt -> sẽ bị loại bỏ).
    """
    if not full_text or not quote:
        return -1, -1

    idx = full_text.find(quote)
    if idx != -1:
        return idx, idx + len(quote)

    # Chuẩn hóa chuỗi khoảng trắng thành \s+ regex
    tokens = [re.escape(tok) for tok in quote.strip().split() if tok]
    if not tokens:
        return -1, -1
    pattern = re.compile(r"\s+".join(tokens))
    m = pattern.search(full_text)
    if m:
        return m.start(), m.end()
    return -1, -1


def verify_findings(
    full_text: str,
    raw_findings: list[dict[str, Any]],
    source: str,
    valid_types: set[str],
    max_quote_chars: int = 240,
) -> list[TextReviewFinding]:
    """
    Hậu kiểm chống bịa (verify_findings):
    - Chặn quote rỗng hoặc vượt quá MAX_QUOTE_CHARS (240).
    - Kiểm tra type nằm trong VALID_TYPES.
    - Xác minh quote thực sự tồn tại trong full_text qua _tim_span; không khớp -> loại bỏ.
    """
    verified: list[TextReviewFinding] = []
    seen: set[tuple[str, int, int]] = set()

    for item in raw_findings:
        if not isinstance(item, dict):
            continue
        ftype = str(item.get("type") or "").strip().lower()
        if ftype not in valid_types:
            continue

        quote = str(item.get("quote") or "").strip()
        if not quote or len(quote) > max_quote_chars:
            continue

        start, end = _tim_span(full_text, quote)
        if start == -1:
            continue

        dedup_key = (ftype, start, end)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        sev = str(item.get("severity") or "warning").strip().lower()
        if sev not in {"warning", "info"}:
            sev = "warning"

        verified.append(
            TextReviewFinding(
                type=ftype,  # type: ignore[arg-type]
                severity=sev,  # type: ignore[arg-type]
                source=source,  # type: ignore[arg-type]
                quote=full_text[start:end],
                suggest=str(item.get("suggest") or "").strip(),
                reason=str(item.get("reason") or "").strip(),
                start=start,
                end=end,
            )
        )

    verified.sort(key=lambda x: x.start)
    return verified


class DocumentReviewService:
    """
    Dịch vụ Soát văn bản Doanh nghiệp đa lớp theo SOAT-VAN-BAN-RULES.md:
    1. Rule Cấu trúc & Trình bày (RuleEngine -> config/rules/chung.yaml)
    2. Rule Cơ học mặt chữ (MechanicalSpellChecker -> config/rules/chinh_ta.yaml)
    3. Rule LLM Soát Chính tả (DOC_SPELL_SYSTEM -> config/rules/review_prompts.yaml)
    4. Rule LLM Soát Chữ nghĩa + Hậu kiểm verify_findings (DOC_REVIEW_SYSTEM -> config/rules/review_prompts.yaml)
    5. Đối chiếu Xung đột Pháp luật & Chính sách Doanh nghiệp (+ Đối chiếu chéo nhiều file)
    """

    def __init__(
        self,
        postgres: Optional[PostgresMetadataClient] = None,
        multi_retriever: Optional[MultiSourceRetriever] = None,
        generator: Optional[LegalAnswerGenerator] = None,
        format_checker: Optional[RuleEngine] = None,
        rule_loader: Optional[RuleLoader] = None,
        mechanical_checker: Optional[MechanicalSpellChecker] = None,
    ):
        self.settings = get_settings()
        self.postgres = postgres or get_postgres_client()
        self.multi_retriever = multi_retriever or get_multi_source_retriever()
        self.generator = generator or get_generator()
        self.rule_loader = rule_loader or RuleLoader()
        self.rule_engine = format_checker or RuleEngine(rule_loader=self.rule_loader)
        self.mechanical_checker = mechanical_checker or MechanicalSpellChecker(rule_loader=self.rule_loader)

    @staticmethod
    def _extract_plain_text(file_path: Path) -> str:
        blocks = EnterpriseIngestionService.parse_enterprise_file_to_blocks(file_path)
        return "\n".join(txt for _, txt in blocks)

    def _extract_non_table_text(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext == ".docx":
            blocks, _, _, _ = self.rule_engine._extract_docx_blocks_and_pages(file_path, heading_max_chars=100)
        else:
            blocks, _ = self.rule_engine._extract_plain_blocks(file_path, heading_max_chars=100)
        return self.mechanical_checker.build_non_table_text(blocks)

    @staticmethod
    def _split_key_clauses_for_audit(text: str, max_clauses: int = 10) -> list[str]:
        raw_parts = re.split(r"(?=(?:^|\n)(?:Điều\s+\d+|ĐIỀU\s+\d+|\d+\.\s+[A-ZĐÁÀẢÃẠ]))", text)
        candidates: list[str] = []
        for part in raw_parts:
            clean = part.strip()
            if len(clean) >= 60:
                candidates.append(clean[:1200])

        if not candidates and text.strip():
            lines = text.splitlines()
            buf: list[str] = []
            cur_len = 0
            for ln in lines:
                if buf and cur_len + len(ln) > 900:
                    candidates.append("\n".join(buf))
                    buf, cur_len = [ln], len(ln)
                else:
                    buf.append(ln)
                    cur_len += len(ln)
            if buf:
                candidates.append("\n".join(buf))

        return candidates[:max_clauses]

    def _call_llm_json(self, system_prompt: str, user_prompt: str) -> Optional[dict]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            if self.settings.llm_provider == "openai_compatible":
                raw = self.generator._generate_openai_compatible(messages)
            else:
                raw = self.generator._generate_ollama(messages)
            return extract_json_object(raw)
        except Exception:
            return None

    def _run_llm_spell_and_review(
        self,
        non_table_text: str,
    ) -> tuple[list[TextReviewFinding], list[TextReviewFinding]]:
        if not non_table_text.strip():
            return [], []

        prompts_cfg = self.rule_loader.load_review_prompts()
        ver_cfg = prompts_cfg.get("verification", {})
        prompts = prompts_cfg.get("prompts", {})

        max_quote_chars = int(ver_cfg.get("max_quote_chars", 240))
        valid_spell_types = {str(x) for x in ver_cfg.get("valid_spell_types", ["spelling"])}
        valid_review_types = {
            str(x) for x in ver_cfg.get("valid_review_types", ["grammar", "wording", "logic", "missing", "spelling"])
        }

        doc_spell_sys = str(prompts.get("doc_spell_system") or "")
        doc_review_sys = str(prompts.get("doc_review_system") or "")

        text_window = non_table_text[:5500]
        spell_findings: list[TextReviewFinding] = []
        review_findings: list[TextReviewFinding] = []

        if doc_spell_sys:
            parsed_spell = self._call_llm_json(doc_spell_sys, f"[VĂN BẢN CẦN SOÁT CHÍNH TẢ]\n{text_window}")
            if parsed_spell and isinstance(parsed_spell.get("findings"), list):
                spell_findings = verify_findings(
                    full_text=non_table_text,
                    raw_findings=parsed_spell["findings"],
                    source="spell_llm",
                    valid_types=valid_spell_types,
                    max_quote_chars=max_quote_chars,
                )

        if doc_review_sys:
            parsed_rev = self._call_llm_json(doc_review_sys, f"[VĂN BẢN CẦN SOÁT CHỮ NGHĨA]\n{text_window}")
            if parsed_rev and isinstance(parsed_rev.get("findings"), list):
                review_findings = verify_findings(
                    full_text=non_table_text,
                    raw_findings=parsed_rev["findings"],
                    source="review_llm",
                    valid_types=valid_review_types,
                    max_quote_chars=max_quote_chars,
                )

        return spell_findings, review_findings

    def _summarize_document(self, filename: str, full_text: str) -> tuple[str, str, list[str]]:
        sys_prompt = """Bạn là chuyên gia rà soát văn bản doanh nghiệp. Hãy đọc văn bản và trả về DUY NHẤT JSON:
{
  "doc_type_guess": "<Loại văn bản, VD: Hợp đồng lao động, Thỏa thuận bảo mật, Quy chế nội bộ, Hợp đồng dịch vụ...>",
  "executive_summary": "<Tóm tắt ngắn gọn 3-5 câu về mục đích, các bên tham gia, quyền/nghĩa vụ chính, thời hạn & giá trị tài chính>",
  "key_entities": ["<Tên bên/tổ chức/chức danh/giá trị/ngày hiệu lực quan trọng>"]
}"""
        parsed = self._call_llm_json(
            sys_prompt,
            f"Tên file: {filename}\n\nNội dung:\n{full_text[:6000]}",
        )
        if not parsed:
            return (
                "Văn bản doanh nghiệp",
                f"Đã đọc tài liệu '{filename}' ({len(full_text)} ký tự). Chưa gọi được LLM để tóm tắt chi tiết.",
                [],
            )
        return (
            str(parsed.get("doc_type_guess") or "Văn bản doanh nghiệp"),
            strip_reasoning_trace(str(parsed.get("executive_summary") or "")),
            [str(x) for x in (parsed.get("key_entities") or [])][:10],
        )

    def _audit_clauses_against_knowledge(
        self,
        filename: str,
        clauses: list[str],
        check_enterprise_policy: bool = True,
    ) -> list[ConflictFinding]:
        if not clauses:
            return []

        legal_pool: dict[str, str] = {}
        enterprise_pool: dict[str, str] = {}

        for cl in clauses[:6]:
            try:
                _, l_ctxs = self.multi_retriever.legal_retriever.retrieve(
                    query=cl[:400],
                    top_k=3,
                    expand_graph=True,
                    use_router=False,
                )
                for lc in l_ctxs:
                    if lc.article_id not in legal_pool:
                        legal_pool[lc.article_id] = (
                            f"[{lc.doc_title} ({lc.doc_number}) - {lc.article_heading}]\n{lc.content[:900]}"
                        )
            except Exception:
                pass

            if check_enterprise_policy:
                try:
                    e_ctxs = self.multi_retriever.retrieve_enterprise_contexts(query=cl[:400], top_k=2)
                    for ec in e_ctxs:
                        sid = ec.get("section_id") or ec.get("doc_id", "")
                        if sid and sid not in enterprise_pool:
                            enterprise_pool[sid] = (
                                f"[{ec.get('doc_title')} ({ec.get('doc_code') or ec.get('version')}) - {ec.get('section_title')}]\n"
                                f"{ec.get('content', '')[:700]}"
                            )
                except Exception:
                    pass

        legal_context_str = "\n\n".join(list(legal_pool.values())[:8]) or "(Chưa có dữ liệu đối chiếu từ Kho Pháp luật)"
        ent_context_str = "\n\n".join(list(enterprise_pool.values())[:5]) or "(Chưa có dữ liệu đối chiếu từ Kho Chính sách Doanh nghiệp)"
        clauses_numbered = "\n\n".join(f"[ĐOẠN #{i + 1}]\n{c}" for i, c in enumerate(clauses))

        sys_prompt = """Bạn là Luật sư nội bộ (In-house Counsel) rà soát văn bản doanh nghiệp.
Hãy đối chiếu các điều khoản trong văn bản doanh nghiệp với [CĂN CỨ PHÁP LUẬT] và [CHÍNH SÁCH NỘI BỘ CÔNG TY], sau đó trả về DUY NHẤT một JSON object:
{
  "findings": [
    {
      "clause_id": "ĐOẠN #1",
      "clause_excerpt": "<trích nguyên văn câu/điều khoản có vấn đề>",
      "severity": "CONFLICT" | "WARNING" | "MISSING" | "COMPLIANT",
      "source_scope": "LAW" | "ENTERPRISE_POLICY",
      "legal_basis": "<Khoản - Điều - Tên văn bản luật hoặc Tên quy chế nội bộ>",
      "explanation": "<Giải thích ngắn gọn vì sao trái luật / rủi ro / thiếu điều khoản>",
      "suggested_revision": "<Đề xuất câu chữ sửa lại cho đúng>"
    }
  ]
}
Chỉ liệt kê các điểm CONFLICT, WARNING, MISSING quan trọng (và tối đa 1-2 điểm COMPLIANT tiêu biểu nếu văn bản ổn). Không bịa điều luật ngoài hồ sơ cung cấp."""

        user_prompt = (
            f"Tên file rà soát: {filename}\n\n"
            f"[CÁC ĐIỀU KHOẢN CẦN RÀ SOÁT]\n{clauses_numbered}\n\n"
            f"[CĂN CỨ PHÁP LUẬT]\n{legal_context_str}\n\n"
            f"[CHÍNH SÁCH NỘI BỘ CÔNG TY]\n{ent_context_str}"
        )
        parsed = self._call_llm_json(sys_prompt, user_prompt)
        if not parsed or not isinstance(parsed.get("findings"), list):
            return []

        findings: list[ConflictFinding] = []
        for item in parsed["findings"]:
            try:
                sev = str(item.get("severity") or "WARNING").upper()
                if sev not in {"CONFLICT", "WARNING", "MISSING", "COMPLIANT"}:
                    sev = "WARNING"
                scope = str(item.get("source_scope") or "LAW").upper()
                if scope not in {"LAW", "ENTERPRISE_POLICY", "CROSS_DOCUMENT"}:
                    scope = "LAW"
                findings.append(
                    ConflictFinding(
                        clause_id=str(item.get("clause_id") or ""),
                        clause_excerpt=str(item.get("clause_excerpt") or "")[:300],
                        severity=sev,  # type: ignore[arg-type]
                        source_scope=scope,  # type: ignore[arg-type]
                        legal_basis=str(item.get("legal_basis") or ""),
                        explanation=str(item.get("explanation") or ""),
                        suggested_revision=str(item.get("suggested_revision") or ""),
                    )
                )
            except Exception:
                continue
        return findings

    def _cross_check_multiple_files(self, files_texts: list[tuple[str, str]]) -> list[ConflictFinding]:
        if len(files_texts) < 2:
            return []

        combined = "\n\n".join(
            f"=== FILE: {fname} ===\n{txt[:3000]}" for fname, txt in files_texts[:5]
        )
        sys_prompt = """Bạn là chuyên gia đối chiếu bộ hồ sơ nhiều tài liệu doanh nghiệp (VD: Hợp đồng + Phụ lục + Thỏa thuận bảo mật).
Hãy kiểm tra xem các file có MÂU THUẪN chéo về ngày tháng, mức lương/giá trị tiền, họ tên/chức danh, thời hạn hoặc nghĩa vụ giữa file này với file kia không.
Trả về DUY NHẤT JSON:
{
  "cross_findings": [
    {
      "clause_id": "<Tên 2 file mâu thuẫn>",
      "clause_excerpt": "<Chi tiết lệch nhau>",
      "severity": "CONFLICT" | "WARNING",
      "source_scope": "CROSS_DOCUMENT",
      "legal_basis": "Đối chiếu chéo hồ sơ đính kèm",
      "explanation": "<Giải thích điểm bất nhất>",
      "suggested_revision": "<Đề xuất đồng bộ>"
    }
  ]
}
Nếu các file nhất quán, trả về {"cross_findings": []}."""

        parsed = self._call_llm_json(sys_prompt, combined)
        if not parsed or not isinstance(parsed.get("cross_findings"), list):
            return []

        results: list[ConflictFinding] = []
        for item in parsed["cross_findings"]:
            try:
                sev = str(item.get("severity") or "WARNING").upper()
                if sev not in {"CONFLICT", "WARNING", "MISSING", "COMPLIANT"}:
                    sev = "WARNING"
                results.append(
                    ConflictFinding(
                        clause_id=str(item.get("clause_id") or ""),
                        clause_excerpt=str(item.get("clause_excerpt") or "")[:300],
                        severity=sev,  # type: ignore[arg-type]
                        source_scope="CROSS_DOCUMENT",
                        legal_basis=str(item.get("legal_basis") or "Đối chiếu chéo hồ sơ"),
                        explanation=str(item.get("explanation") or ""),
                        suggested_revision=str(item.get("suggested_revision") or ""),
                    )
                )
            except Exception:
                continue
        return results

    def review_files(
        self,
        files: list[tuple[str, Path]],
        style_profile_id: str = "corporate_default",
        check_enterprise_policy: bool = True,
        save_history: bool = True,
    ) -> DocumentReviewResponse:
        profile = self.postgres.get_style_profile(style_profile_id)
        file_results: list[SingleFileReviewResult] = []
        files_texts: list[tuple[str, str]] = []

        for orig_name, path in files:
            full_text = self._extract_plain_text(path)
            non_table_text = self._extract_non_table_text(path)
            files_texts.append((orig_name, full_text))

            # 1. RuleEngine (chung.yaml: structure, consistency, page)
            format_report = self.rule_engine.audit_file(path, profile=profile)
            # 2. Rule Cơ học mặt chữ (chinh_ta.yaml: co_hoc)
            mechanical_findings = self.mechanical_checker.check_text(non_table_text)
            # 3 & 4. LLM Soát chính tả + LLM Soát chữ nghĩa (verify_findings)
            spelling_findings, text_review_findings = self._run_llm_spell_and_review(non_table_text)
            # 5. Tóm tắt & Audit xung đột pháp luật / chính sách nội bộ
            doc_type_guess, summary, entities = self._summarize_document(orig_name, full_text)
            clauses = self._split_key_clauses_for_audit(full_text)
            conflicts = self._audit_clauses_against_knowledge(
                orig_name,
                clauses,
                check_enterprise_policy=check_enterprise_policy,
            )

            file_results.append(
                SingleFileReviewResult(
                    filename=orig_name,
                    doc_type_guess=doc_type_guess,
                    executive_summary=summary,
                    key_entities=entities,
                    document_text=non_table_text,
                    format_report=format_report,
                    mechanical_findings=mechanical_findings,
                    spelling_findings=spelling_findings,
                    text_review_findings=text_review_findings,
                    conflict_findings=conflicts,
                )
            )

        cross_findings = self._cross_check_multiple_files(files_texts)

        all_findings = cross_findings + [f for r in file_results for f in r.conflict_findings]
        if any(f.severity == "CONFLICT" for f in all_findings) or any(
            r.format_report.score < 65 for r in file_results
        ):
            risk = "HIGH"
        elif (
            any(f.severity in {"WARNING", "MISSING"} for f in all_findings)
            or any(r.format_report.score < 85 for r in file_results)
            or any(r.mechanical_findings or r.spelling_findings or r.text_review_findings for r in file_results)
        ):
            risk = "MEDIUM"
        else:
            risk = "LOW"

        report = DocumentReviewResponse(
            review_id=f"REV_{uuid4().hex[:10].upper()}",
            created_at=datetime.now(timezone.utc).isoformat(),
            files_count=len(files),
            file_results=file_results,
            cross_document_findings=cross_findings,
            overall_risk_level=risk,  # type: ignore[arg-type]
        )

        if save_history:
            try:
                self.postgres.save_review_report(report)
            except Exception:
                pass

        return report


@lru_cache
def get_document_review_service() -> DocumentReviewService:
    return DocumentReviewService()
