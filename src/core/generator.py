import json
from collections.abc import Iterator
from functools import lru_cache
from typing import Any, Optional

import httpx

from src.core.config import get_settings
from src.core.query_processor import AnalyzedQuery, strip_reasoning_trace
from src.models.schemas import ChatMessage, LegalCitation, RetrievedArticleContext

LEGAL_SYSTEM_PROMPT = """Bạn là Trợ lý Tư vấn Pháp lý Việt Nam chuyên nghiệp, linh hoạt, chính xác và khách quan.

NGUYÊN TẮC PHẢN HỒI LINH HOẠT THEO Ý ĐỊNH NGƯỜI DÙNG:
- Nếu [TIN NHẮN HIỆN TẠI] chỉ là lời chào hỏi, cảm ơn, xã giao hoặc chưa nêu câu hỏi pháp lý cụ thể: hãy phản hồi thân thiện, tự nhiên, ngắn gọn (1-2 câu) và hỏi người dùng cần hỗ trợ vấn đề pháp lý gì. TUYỆT ĐỐI KHÔNG tự ý tóm tắt hay phân tích các điều luật trong hồ sơ hoặc trả lời lại câu hỏi của các lượt trước khi người dùng không yêu cầu.
- Khi [TIN NHẮN HIỆN TẠI] là câu hỏi hoặc tình huống pháp lý cần tư vấn, hãy tuân thủ nghiêm ngặt 5 quy tắc sau:
  1. CHỈ sử dụng thông tin trong [HỒ SƠ CĂN CỨ PHÁP LÝ] được cung cấp để kết luận pháp lý. Không tự bịa số Điều, mức phạt, thời hạn ngoài tài liệu.
  2. Nếu hồ sơ chưa đủ quy định để kết luận cho câu hỏi, hãy nêu rõ phần nào đã có căn cứ và phần nào hệ thống chưa có dữ liệu văn bản tương ứng.
  3. Trích dẫn rõ ràng: **Khoản (nếu có) – Điều – Tên văn bản (Số hiệu)** (Ví dụ: *Theo điểm a khoản 1 Điều 35 Bộ luật Lao động (45/2019/QH14)...*).
  4. Kết nối logic giữa [Điều chính] và [Điều được dẫn chiếu / Văn bản sửa đổi] nếu chúng liên quan trực tiếp đến câu hỏi.
  5. Cảnh báo rõ nếu điều luật có ghi chú "Hết hiệu lực", "Hết hiệu lực một phần" hoặc "Đã được sửa đổi/bổ sung"."""


class LegalAnswerGenerator:
    """
    Sinh câu trả lời tư vấn pháp lý thích ứng theo ngữ cảnh:
    - Trả lời trực tiếp tự nhiên cho các tin nhắn xã giao / làm rõ yêu cầu (không gán ép hồ sơ luật).
    - Phân tích chặt chẽ kèm trích dẫn khi có câu hỏi pháp lý và hồ sơ từ GraphRAG.
    - Tự động lọc bỏ phần nháp suy nghĩ (<think>...</think>) nếu bật STRIP_THINKING_OUTPUT.
    """

    def __init__(self):
        self.settings = get_settings()

    @staticmethod
    def format_legal_dossier(contexts: list[RetrievedArticleContext]) -> str:
        if not contexts:
            return "Không tìm thấy điều luật nào liên quan trong cơ sở dữ liệu."

        blocks: list[str] = []
        for idx, ctx in enumerate(contexts, start=1):
            prov_str = ", ".join(ctx.referenced_from)
            source_tag = {
                "direct_match": "Điều tra cứu đích danh",
                "vector_hybrid": "Điều tra cứu chính",
                "parent_top_down": f"Điều thuộc Chế định/Mục tổng quan ({prov_str})" if prov_str else "Điều thuộc Mục tổng quan",
                "sibling_adjacent": f"Điều liền kề cùng Mục/Chương - Quy định bổ trợ/Ngoại lệ ({prov_str})"
                if prov_str
                else "Điều liền kề cùng Mục/Chương",
                "semantic_elaboration": f"Quy định hướng dẫn / Cụ thể hóa liên văn bản ({prov_str})"
                if prov_str
                else "Quy định hướng dẫn liên văn bản",
                "graph_reference": f"Điều được dẫn chiếu từ: {prov_str}" if prov_str else "Điều được dẫn chiếu liên quan",
                "graph_amendment": "Quy định sửa đổi / bổ sung mới hơn",
            }.get(ctx.retrieval_source, "Căn cứ pháp lý")

            header_lines = [
                f"--- CĂN CỨ #{idx} [{source_tag}] ---",
                f"Văn bản: {ctx.doc_title} | Số hiệu: {ctx.doc_number}",
                f"Tình trạng hiệu lực: {ctx.status}",
            ]
            if ctx.chapter_title:
                loc = f"{ctx.chapter_title}" + (f" > {ctx.section_title}" if ctx.section_title else "")
                header_lines.append(f"Vị trí: {loc}")
            if ctx.amended_by:
                header_lines.append(f"⚠️ Lưu ý sửa đổi/thay thế bởi: {', '.join(ctx.amended_by)}")
            if ctx.guided_by:
                header_lines.append(f"ℹ️ Văn bản hướng dẫn chi tiết: {', '.join(ctx.guided_by)}")
            if ctx.defined_concepts:
                header_lines.append("📖 Giải thích thuật ngữ pháp lý liên quan: " + " | ".join(ctx.defined_concepts))

            header_lines.append("Nội dung quy định:")
            header_lines.append(ctx.content.strip())
            blocks.append("\n".join(header_lines))

        return "\n\n".join(blocks)

    @staticmethod
    def extract_citations(contexts: list[RetrievedArticleContext]) -> list[LegalCitation]:
        return [
            LegalCitation(
                article_id=ctx.article_id,
                doc_title=ctx.doc_title,
                doc_number=ctx.doc_number,
                article_heading=ctx.article_heading,
                status=ctx.status,
                retrieval_source=ctx.retrieval_source,
                referenced_from=ctx.referenced_from,
            )
            for ctx in contexts
        ]

    def _build_messages(
        self,
        question: str,
        contexts: list[RetrievedArticleContext],
        history: Optional[list[ChatMessage]] = None,
        standalone_query: Optional[str] = None,
    ) -> list[dict[str, str]]:
        dossier = self.format_legal_dossier(contexts)
        messages: list[dict[str, str]] = [{"role": "system", "content": LEGAL_SYSTEM_PROMPT}]

        if history:
            for msg in history[-6:]:
                messages.append({"role": msg.role, "content": msg.content})

        rewritten_note = ""
        if standalone_query and standalone_query.strip() and standalone_query.strip() != question.strip():
            rewritten_note = f"\n[Ý ĐỊNH TRUY VẤN ĐÃ LÀM RÕ TỪ NGỮ CẢNH]\n{standalone_query.strip()}\n"

        user_prompt = (
            f"[HỒ SƠ CĂN CỨ PHÁP LÝ]\n{dossier}\n"
            f"{rewritten_note}\n"
            f"[TIN NHẮN HIỆN TẠI]\n{question.strip()}"
        )
        messages.append({"role": "user", "content": user_prompt})
        return messages

    def generate(
        self,
        question: str,
        contexts: list[RetrievedArticleContext],
        history: Optional[list[ChatMessage]] = None,
        analyzed: Optional[AnalyzedQuery] = None,
    ) -> str:
        # 1. Nếu Query Router đã xác định đây là xã giao / ngoài phạm vi / cần hỏi rõ thêm -> phản hồi trực tiếp
        if analyzed is not None and not analyzed.needs_retrieval and analyzed.direct_reply:
            return analyzed.direct_reply

        # 2. Nếu là câu hỏi pháp lý nhưng DB không có điều luật nào khớp
        if not contexts:
            return (
                "Hiện chưa tìm thấy văn bản hoặc điều luật liên quan trong cơ sở dữ liệu để giải đáp vấn đề này. "
                "Bạn có thể mô tả cụ thể hơn tình huống pháp lý hoặc nạp bổ sung văn bản pháp luật tương ứng vào hệ thống."
            )

        messages = self._build_messages(
            question=question,
            contexts=contexts,
            history=history,
            standalone_query=analyzed.standalone_query if analyzed else None,
        )

        if self.settings.llm_provider == "openai_compatible":
            raw_answer = self._generate_openai_compatible(messages)
        else:
            raw_answer = self._generate_ollama(messages)

        if self.settings.strip_thinking_output:
            return strip_reasoning_trace(raw_answer)
        return raw_answer

    # ==========================================
    # Multi-Source Enterprise + Legal + General Chat
    # ==========================================

    @staticmethod
    def format_enterprise_dossier(enterprise_contexts: list[dict[str, Any]]) -> str:
        if not enterprise_contexts:
            return "Không tìm thấy tài liệu nội bộ doanh nghiệp liên quan."

        blocks: list[str] = []
        for idx, ent in enumerate(enterprise_contexts, start=1):
            lines = [
                f"--- TÀI LIỆU DOANH NGHIỆP #{idx} [{ent.get('category', '')} | {ent.get('department', '')}] ---",
                f"Tên tài liệu: {ent.get('doc_title', '')} | Mã/Phiên bản: {ent.get('doc_code') or ent.get('version', '')}",
                f"Mục: {ent.get('section_title', '')} | Tình trạng: {ent.get('status', '')}",
            ]
            if ent.get("superseded_by"):
                lines.append(f"⚠️ Đã bị thay thế bởi: {', '.join(ent['superseded_by'])}")
            if ent.get("amended_by"):
                lines.append(f"ℹ️ Đã được sửa đổi bởi: {', '.join(ent['amended_by'])}")
            lines.append("Nội dung quy định nội bộ:")
            lines.append(str(ent.get("content", "")).strip())
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def _build_multi_source_messages(
        self,
        question: str,
        scope_used: str,
        legal_contexts: list[RetrievedArticleContext],
        enterprise_contexts: list[dict[str, Any]],
        suggested_templates: list[dict[str, Any]],
        history: Optional[list[ChatMessage]] = None,
    ) -> list[dict[str, str]]:
        if scope_used == "general":
            sys_prompt = (
                "Bạn là Trợ lý AI Doanh nghiệp & Pháp lý Việt Nam thông minh, thân thiện. "
                "Hãy trả lời câu hỏi kiến thức chung, nghiệp vụ nhân sự/vận hành hoặc yêu cầu soạn thảo thông thường của người dùng "
                "một cách rõ ràng, thực tế và lịch sự bằng tiếng Việt."
            )
            msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
            for m in (history or [])[-6:]:
                msgs.append({"role": m.role, "content": m.content})
            msgs.append({"role": "user", "content": question.strip()})
            return msgs

        if scope_used == "template":
            tpl_lines = [
                f"- {t.get('name')} (ID: `{t.get('template_id')}`, Nhóm: {t.get('category')}): {t.get('description', '')}"
                for t in suggested_templates
            ]
            tpl_info = "\n".join(tpl_lines) if tpl_lines else "Hiện chưa có mẫu phù hợp trong Kho Template."
            sys_prompt = (
                "Bạn là Trợ lý Soạn thảo Văn bản Doanh nghiệp. Hãy giới thiệu mẫu văn bản phù hợp nhất từ danh sách sau "
                "và hướng dẫn người dùng chuyển sang tab 'Soạn thảo theo Template' hoặc cung cấp các thông tin cần điền."
            )
            return [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"[KHO TEMPLATE GỢI Ý]\n{tpl_info}\n\n[YÊU CẦU]\n{question.strip()}"},
            ]

        legal_dossier = self.format_legal_dossier(legal_contexts)
        ent_dossier = self.format_enterprise_dossier(enterprise_contexts)
        multi_sys_prompt = """Bạn là Trợ lý Pháp lý & Quản trị Doanh nghiệp Việt Nam.
QUY TẮC BẮT BUỘC:
1. Phân tách rạch ròi nguồn thông tin:
   - Quy định nhà nước: trích dẫn rõ **Khoản – Điều – Tên văn bản (Số hiệu)** từ [HỒ SƠ PHÁP LUẬT].
   - Quy định nội bộ: trích dẫn rõ **Mục – Tên tài liệu doanh nghiệp (Mã/Phiên bản)** từ [HỒ SƠ TÀI LIỆU DOANH NGHIỆP].
2. Nếu có sự ĐỐI CHIẾU hoặc MÂU THUẪN giữa quy định công ty và pháp luật Việt Nam (ví dụ quy chế công ty thấp hơn quyền lợi tối thiểu trong luật), BẮT BUỘC phải chỉ rõ điểm xung đột và nhấn mạnh nguyên tắc ưu tiên tuân thủ pháp luật.
3. Không bịa đặt số Điều luật hoặc quy định nội bộ không có trong hồ sơ. Nếu thiếu dữ liệu ở kho nào, hãy nêu rõ."""

        msgs = [{"role": "system", "content": multi_sys_prompt}]
        for m in (history or [])[-6:]:
            msgs.append({"role": m.role, "content": m.content})

        parts: list[str] = []
        if scope_used in {"legal", "hybrid"}:
            parts.append(f"[HỒ SƠ PHÁP LUẬT]\n{legal_dossier}")
        if scope_used in {"enterprise", "hybrid"}:
            parts.append(f"[HỒ SƠ TÀI LIỆU DOANH NGHIỆP]\n{ent_dossier}")
        parts.append(f"[CÂU HỎI CỦA NGƯỜI DÙNG]\n{question.strip()}")

        msgs.append({"role": "user", "content": "\n\n".join(parts)})
        return msgs

    def generate_multi_source(
        self,
        question: str,
        retrieval_bundle: dict[str, Any],
        history: Optional[list[ChatMessage]] = None,
    ) -> str:
        analyzed: AnalyzedQuery = retrieval_bundle["analyzed"]
        scope_used: str = retrieval_bundle["scope_used"]
        legal_contexts: list[RetrievedArticleContext] = retrieval_bundle["legal_contexts"]
        enterprise_contexts: list[dict[str, Any]] = retrieval_bundle["enterprise_contexts"]
        suggested_templates: list[dict[str, Any]] = retrieval_bundle.get("suggested_templates", [])

        if scope_used in {"chitchat", "clarification"} and analyzed.direct_reply:
            return analyzed.direct_reply

        if scope_used == "legal" and not legal_contexts:
            return "Hiện chưa tìm thấy văn bản pháp luật liên quan trong cơ sở dữ liệu để giải đáp câu hỏi này."
        if scope_used == "enterprise" and not enterprise_contexts:
            return "Hiện chưa tìm thấy tài liệu nội bộ doanh nghiệp nào phù hợp trong Kho Tài liệu Doanh nghiệp."
        if scope_used == "hybrid" and not legal_contexts and not enterprise_contexts:
            return "Chưa tìm thấy dữ liệu phù hợp trong cả Kho Pháp luật và Kho Tài liệu Doanh nghiệp."

        msgs = self._build_multi_source_messages(
            question=question,
            scope_used=scope_used,
            legal_contexts=legal_contexts,
            enterprise_contexts=enterprise_contexts,
            suggested_templates=suggested_templates,
            history=history,
        )
        raw = (
            self._generate_openai_compatible(msgs)
            if self.settings.llm_provider == "openai_compatible"
            else self._generate_ollama(msgs)
        )
        return strip_reasoning_trace(raw) if self.settings.strip_thinking_output else raw

    def stream_generate_multi_source(
        self,
        question: str,
        retrieval_bundle: dict[str, Any],
        history: Optional[list[ChatMessage]] = None,
    ) -> Iterator[str]:
        analyzed: AnalyzedQuery = retrieval_bundle["analyzed"]
        scope_used: str = retrieval_bundle["scope_used"]
        legal_contexts: list[RetrievedArticleContext] = retrieval_bundle["legal_contexts"]
        enterprise_contexts: list[dict[str, Any]] = retrieval_bundle["enterprise_contexts"]
        suggested_templates: list[dict[str, Any]] = retrieval_bundle.get("suggested_templates", [])

        if scope_used in {"chitchat", "clarification"} and analyzed.direct_reply:
            yield analyzed.direct_reply
            return
        if scope_used == "legal" and not legal_contexts:
            yield "Hiện chưa tìm thấy văn bản pháp luật liên quan trong cơ sở dữ liệu để giải đáp câu hỏi này."
            return
        if scope_used == "enterprise" and not enterprise_contexts:
            yield "Hiện chưa tìm thấy tài liệu nội bộ doanh nghiệp nào phù hợp trong Kho Tài liệu Doanh nghiệp."
            return

        msgs = self._build_multi_source_messages(
            question=question,
            scope_used=scope_used,
            legal_contexts=legal_contexts,
            enterprise_contexts=enterprise_contexts,
            suggested_templates=suggested_templates,
            history=history,
        )
        raw_stream = (
            self._stream_openai_compatible(msgs)
            if self.settings.llm_provider == "openai_compatible"
            else self._stream_ollama(msgs)
        )
        if not self.settings.strip_thinking_output:
            yield from raw_stream
            return
        yield from self._filter_thinking_from_stream(raw_stream)

    def stream_generate(
        self,
        question: str,
        contexts: list[RetrievedArticleContext],
        history: Optional[list[ChatMessage]] = None,
        analyzed: Optional[AnalyzedQuery] = None,
    ) -> Iterator[str]:
        if analyzed is not None and not analyzed.needs_retrieval and analyzed.direct_reply:
            yield analyzed.direct_reply
            return

        if not contexts:
            yield (
                "Hiện chưa tìm thấy văn bản hoặc điều luật liên quan trong cơ sở dữ liệu để giải đáp vấn đề này. "
                "Bạn có thể mô tả cụ thể hơn tình huống pháp lý hoặc nạp bổ sung văn bản pháp luật tương ứng."
            )
            return

        messages = self._build_messages(
            question=question,
            contexts=contexts,
            history=history,
            standalone_query=analyzed.standalone_query if analyzed else None,
        )
        raw_stream = (
            self._stream_openai_compatible(messages)
            if self.settings.llm_provider == "openai_compatible"
            else self._stream_ollama(messages)
        )

        if not self.settings.strip_thinking_output:
            yield from raw_stream
            return

        yield from self._filter_thinking_from_stream(raw_stream)

    @staticmethod
    def _filter_thinking_from_stream(token_stream: Iterator[str]) -> Iterator[str]:
        """
        Bộ lọc streaming thông minh: ẩn khối <think>...</think> (hoặc 'Here's a thinking process... </think>')
        mà vẫn stream mượt phần câu trả lời chính ngay sau thẻ </think>.
        """
        probe_buffer = ""
        in_thinking = False
        probe_decided = False

        for chunk in token_stream:
            if not probe_decided:
                probe_buffer += chunk
                stripped_lead = probe_buffer.lstrip()
                lower_lead = stripped_lead.lower()

                if not stripped_lead:
                    continue

                if lower_lead.startswith("<think>") or lower_lead.startswith("here's a thinking process"):
                    in_thinking = True
                    probe_decided = True
                elif len(stripped_lead) >= 28 or "\n" in stripped_lead:
                    # Không mở đầu bằng thinking block -> xả buffer stream luôn
                    probe_decided = True
                    yield probe_buffer
                    probe_buffer = ""
                    continue
                else:
                    continue

            if in_thinking:
                if not probe_buffer:
                    probe_buffer = chunk
                else:
                    probe_buffer += chunk

                end_idx = probe_buffer.lower().find("</think>")
                if end_idx != -1:
                    after_think = probe_buffer[end_idx + len("</think>") :].lstrip()
                    in_thinking = False
                    probe_buffer = ""
                    if after_think:
                        yield after_think
            else:
                yield chunk

        # Nếu stream kết thúc mà chưa xả hết buffer (VD: model không đóng thẻ </think> hoặc câu rất ngắn)
        if probe_buffer and not in_thinking:
            yield probe_buffer
        elif probe_buffer and in_thinking:
            cleaned = strip_reasoning_trace(probe_buffer)
            if cleaned:
                yield cleaned

    def _generate_ollama(self, messages: list[dict[str, str]]) -> str:
        import ollama

        client = ollama.Client(host=self.settings.ollama_base_url)
        resp = client.chat(
            model=self.settings.ollama_model,
            messages=messages,
            options={"temperature": self.settings.llm_temperature},
        )
        return resp["message"]["content"]

    def _stream_ollama(self, messages: list[dict[str, str]]) -> Iterator[str]:
        import ollama

        client = ollama.Client(host=self.settings.ollama_base_url)
        stream = client.chat(
            model=self.settings.ollama_model,
            messages=messages,
            stream=True,
            options={"temperature": self.settings.llm_temperature},
        )
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                yield token

    def _generate_openai_compatible(self, messages: list[dict[str, str]]) -> str:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"

        payload = {
            "model": self.settings.openai_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "stream": False,
        }
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    def _stream_openai_compatible(self, messages: list[dict[str, str]]) -> Iterator[str]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"

        payload = {
            "model": self.settings.openai_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "stream": True,
        }
        with httpx.Client(timeout=120.0) as client:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {}).get("content", "")
                        if delta:
                            yield delta
                    except Exception:
                        continue


@lru_cache
def get_generator() -> LegalAnswerGenerator:
    return LegalAnswerGenerator()
