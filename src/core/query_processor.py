import json
import re
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import httpx

from src.core.config import get_settings
from src.models.schemas import ChatMessage
from src.services.rewrite_service import DOC_NUMBER_REGEX

QueryIntent = Literal[
    "legal_query",
    "enterprise_query",
    "hybrid_legal_enterprise",
    "general_knowledge",
    "draft_from_template",
    "chitchat",
    "clarification_needed",
    "out_of_domain",
]

QUERY_ARTICLE_RE = re.compile(
    r"(?:các\s+điều|điều)\s+(\d+[a-zđ]?(?:\s*,\s*\d+[a-zđ]?)*(?:\s+(?:và|hoặc)\s+\d+[a-zđ]?)?)",
    re.IGNORECASE,
)

# Chỉ dùng khi fallback (không bật LLM Router hoặc LLM offline) - tuyệt đối không ghép theo độ dài câu ngắn
FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(trường hợp đó|trường hợp này|hành vi đó|điều này|điều đó|khoản này|khoản đó|luật này|luật đó|như vậy)\b",
    re.IGNORECASE,
)

ROUTER_SYSTEM_PROMPT = """Bạn là bộ lập kế hoạch truy vấn (Dynamic Query Planner) của hệ thống Trợ lý Pháp lý & Doanh nghiệp.
Hệ thống hiện có đúng 2 công cụ tra cứu dữ liệu:
1. "search_vietnamese_law": Tra cứu Kho 1 (Văn bản Pháp luật Việt Nam: Bộ luật, Luật, Nghị định, Thông tư).
2. "search_enterprise_docs": Tra cứu Kho 2 (Tài liệu Nội bộ Doanh nghiệp dựa trên danh mục tài liệu thực tế đang có).

Dựa vào [DANH MỤC TÀI LIỆU HIỆN CÓ], [LỊCH SỬ HỘI THOẠI] và [TIN NHẮN MỚI NHẤT], hãy tự quyết định xem:
- Có cần tra cứu dữ liệu hay không?
- Nếu cần, gọi công cụ nào (chỉ Kho 1, chỉ Kho 2, hay gọi ĐỒNG THỜI cả 2)?
- Và viết câu "query" tối ưu nhất cho từng công cụ được chọn.

Trả về DUY NHẤT một JSON object hợp lệ:
{
  "intent": "chitchat" | "clarification_needed" | "general_knowledge" | "legal_query" | "enterprise_query" | "hybrid_legal_enterprise",
  "direct_reply": "<chỉ điền câu trả lời ngắn gọn nếu là chitchat hoặc clarification_needed, ngược lại để chuỗi rỗng>",
  "tool_calls": [
    {
      "tool": "search_vietnamese_law" | "search_enterprise_docs",
      "query": "<câu truy vấn độc lập tối ưu cho kho này>"
    }
  ]
}

Nguyên tắc quyết định:
- **Ưu tiên nối tiếp & bổ sung ngữ cảnh (Follow-up / Refinement)**: Nếu [TIN NHẮN MỚI NHẤT] là cụm từ ngắn, đại từ thay thế hoặc thông tin bổ sung đối tượng/điều kiện cho câu hỏi ở lượt ngay trước đó trong [LỊCH SỬ HỘI THOẠI] (VD: sau câu hỏi vượt đèn đỏ người dùng nhắn thêm "tôi đi ô tô", "còn xe máy thì sao", "hợp đồng 12 tháng", "nếu đã ký phụ lục thì sao"...), TUYỆT ĐỐI KHÔNG xếp vào "clarification_needed". Hãy gộp đầy đủ ngữ cảnh từ lượt trước với thông tin bổ sung mới để tạo thành câu "query" hoàn chỉnh, độc lập (VD: "Mức phạt tiền đối với người điều khiển xe ô tô có hành vi không chấp hành hiệu lệnh của đèn tín hiệu giao thông (vượt đèn đỏ)").
- Chỉ phân loại là "chitchat" (chào hỏi/cảm ơn) hoặc "clarification_needed" (khi câu hỏi thực sự mơ hồ VÀ không liên quan/bổ sung cho lượt trước): để "tool_calls": [] và điền "direct_reply".
- Nếu là câu hỏi kiến thức phổ thông, kỹ năng chung không cần tra cứu tài liệu nào ("general_knowledge"): để "tool_calls": [] và "direct_reply": "".
- Nếu chỉ cần tra cứu Pháp luật ("legal_query"): dùng "search_vietnamese_law". **Nếu câu hỏi chứa nhiều hành vi hoặc vấn đề pháp lý tách biệt** (VD: vừa đốt nhà vừa lấy tiền; vừa hỏi mức phạt vừa hỏi thủ tục khởi kiện), hãy **tách thành 2–3 lệnh "search_vietnamese_law" riêng biệt**, mỗi lệnh chỉ tập trung đúng 1 hành vi/tội danh cụ thể (KHÔNG tự thêm tội danh khác mà người dùng không nêu).
- Nếu chỉ cần tra cứu Tài liệu Doanh nghiệp ("enterprise_query"): "tool_calls" chỉ chứa 1 lệnh "search_enterprise_docs".
- Nếu cần đối chiếu cả Luật lẫn Tài liệu Doanh nghiệp hoặc câu hỏi liên quan đến cả hai ("hybrid_legal_enterprise"): "tool_calls" chứa cả 2 lệnh với query phù hợp cho từng kho.
- Chuẩn hóa ngôn ngữ đời thường sang thuật ngữ pháp lý trong "query" của "search_vietnamese_law" (VD: "chém chết" -> "tội giết người"; "đốt nhà" -> "tội hủy hoại hoặc cố ý làm hư hỏng tài sản"; "lấy tiền" -> "tội cướp tài sản, trộm cắp tài sản"; "bỏ trốn" -> "trốn tránh trách nhiệm hình sự, tình tiết tăng nặng"; "đuổi việc" -> "đơn phương chấm dứt hợp đồng lao động, kỷ luật sa thải"), đồng thời giữ nguyên số Điều/số hiệu văn bản nếu có."""


def strip_reasoning_trace(text: str) -> str:
    """
    Loại bỏ phần suy luận nháp (<think>...</think> hoặc '... </think>' không có thẻ mở)
    của các reasoning models (như Qwen3, DeepSeek-R1).
    """
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>", cleaned, flags=re.IGNORECASE)
        cleaned = parts[-1]
    return cleaned.strip()


def extract_json_object(raw_text: str) -> Optional[dict]:
    """Trích xuất JSON an toàn từ phản hồi LLM (kể cả khi bọc trong markdown codefence hoặc sau </think>)."""
    cleaned = strip_reasoning_trace(raw_text)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


@dataclass
class PlannedToolCall:
    tool: Literal["search_vietnamese_law", "search_enterprise_docs"]
    query: str


@dataclass
class AnalyzedQuery:
    original_query: str
    standalone_query: str
    detected_articles: list[str]
    detected_doc_numbers: list[str]
    effective_doc_filter: Optional[str]
    intent: QueryIntent = "legal_query"
    direct_reply: str = ""
    tool_calls: Optional[list[PlannedToolCall]] = None

    @property
    def needs_retrieval(self) -> bool:
        if self.tool_calls is not None:
            return len(self.tool_calls) > 0
        return (
            self.intent in {"legal_query", "enterprise_query", "hybrid_legal_enterprise"}
            and bool(self.standalone_query.strip())
        )


class LegalQueryProcessor:
    """
    Bộ điều phối & phân tích truy vấn thông minh (không hard-code từ khóa chào hỏi):
    1. Dùng LLM phân loại ngữ nghĩa ý định (legal_query / chitchat / clarification_needed / out_of_domain)
       và viết lại câu hỏi nối tiếp thành câu truy vấn độc lập.
    2. Bóc tách số Điều ('Điều 36') và số hiệu văn bản ('45/2019/QH14') trên câu truy vấn pháp lý.
    """

    def __init__(
        self,
        enable_llm_router: Optional[bool] = None,
        llm_caller: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ):
        self.settings = get_settings()
        self.enable_llm_router = (
            self.settings.enable_llm_query_router if enable_llm_router is None else enable_llm_router
        )
        self._llm_caller = llm_caller

    def extract_entities(self, query: str) -> tuple[list[str], list[str]]:
        if not query:
            return [], []

        articles: list[str] = []
        for match in QUERY_ARTICLE_RE.finditer(query):
            nums = re.findall(r"\b(\d+[a-zđ]?)\b", match.group(1), re.IGNORECASE)
            for n in nums:
                low = n.lower()
                if low not in articles:
                    articles.append(low)

        doc_numbers: list[str] = []
        for match in DOC_NUMBER_REGEX.finditer(query):
            num = match.group(1).upper()
            if num not in doc_numbers:
                doc_numbers.append(num)

        return articles, doc_numbers

    def _call_router_llm(self, messages: list[dict[str, str]]) -> str:
        if self._llm_caller is not None:
            return self._llm_caller(messages)

        if self.settings.llm_provider == "openai_compatible":
            url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
            headers = {"Content-Type": "application/json"}
            if self.settings.openai_api_key:
                headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"
            payload = {
                "model": self.settings.openai_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 350,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            with httpx.Client(timeout=15.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"]

        import ollama

        client = ollama.Client(host=self.settings.ollama_base_url)
        kwargs = {
            "model": self.settings.ollama_model,
            "messages": messages,
            "format": "json",
            "options": {"temperature": 0.0, "num_predict": 300},
        }
        try:
            resp = client.chat(**kwargs, think=False)
        except TypeError:
            resp = client.chat(**kwargs)
        return resp["message"]["content"]

    def route_and_rewrite(
        self,
        question: str,
        history: Optional[list[ChatMessage]] = None,
    ) -> tuple[QueryIntent, str, str]:
        clean_q = question.strip()
        if not clean_q:
            return (
                "clarification_needed",
                "",
                "Xin chào! Bạn vui lòng nhập câu hỏi hoặc tình huống pháp lý cần tra cứu nhé.",
            )

        if self.enable_llm_router:
            history_lines: list[str] = []
            for msg in (history or [])[-4:]:
                role_label = "Người dùng" if msg.role == "user" else "Trợ lý"
                snippet = msg.content.strip()[:280]
                history_lines.append(f"- {role_label}: {snippet}")

            history_block = "\n".join(history_lines) if history_lines else "(Chưa có lịch sử)"
            router_user_prompt = (
                f"[LỊCH SỬ HỘI THOẠI GẦN ĐÂY]\n{history_block}\n\n"
                f"[TIN NHẮN MỚI NHẤT CỦA NGƯỜI DÙNG]\n{clean_q}"
            )
            messages = [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": router_user_prompt},
            ]
            try:
                raw_resp = self._call_router_llm(messages)
                parsed = extract_json_object(raw_resp)
                if parsed:
                    valid_intents = {
                        "legal_query",
                        "enterprise_query",
                        "hybrid_legal_enterprise",
                        "general_knowledge",
                        "draft_from_template",
                        "chitchat",
                        "clarification_needed",
                        "out_of_domain",
                    }
                    intent_val = str(parsed.get("intent") or "legal_query").strip().lower()
                    if intent_val not in valid_intents:
                        intent_val = "legal_query"
                    standalone = str(parsed.get("standalone_query") or "").strip()
                    direct_reply = strip_reasoning_trace(str(parsed.get("direct_reply") or ""))

                    if intent_val in {"legal_query", "enterprise_query", "hybrid_legal_enterprise", "general_knowledge", "draft_from_template"}:
                        return intent_val, (standalone or clean_q), ""  # type: ignore[return-value]
                    if direct_reply:
                        return intent_val, "", direct_reply  # type: ignore[return-value]
            except Exception:
                # Nếu LLM tạm thời không phản hồi (VD: chỉ gọi /search không bật Ollama), fallback an toàn bên dưới
                pass

        # Fallback khi tắt LLM Router hoặc gọi /api/v1/search thuần túy:
        # CHỈ ghép ngữ cảnh câu trước nếu câu hiện tại thực sự chứa đại từ tham chiếu pháp lý
        standalone_fallback = clean_q
        if history and FOLLOWUP_PRONOUN_RE.search(clean_q):
            user_turns = [m.content.strip() for m in history if m.role == "user" and m.content.strip()]
            if user_turns:
                standalone_fallback = f"{user_turns[-1]} — Câu hỏi tiếp theo: {clean_q}"

        return "legal_query", standalone_fallback, ""

    def analyze(
        self,
        question: str,
        history: Optional[list[ChatMessage]] = None,
        explicit_doc_filter: Optional[str] = None,
        use_router: bool = True,
    ) -> AnalyzedQuery:
        if use_router:
            intent, standalone, direct_reply = self.route_and_rewrite(question, history)
        else:
            # Dùng cho endpoint /api/v1/search tra cứu trực tiếp không cần gọi LLM Router
            intent, standalone, direct_reply = "legal_query", question.strip(), ""

        if intent not in {"legal_query", "enterprise_query", "hybrid_legal_enterprise"}:
            return AnalyzedQuery(
                original_query=question.strip(),
                standalone_query=standalone,
                detected_articles=[],
                detected_doc_numbers=[],
                effective_doc_filter=None,
                intent=intent,
                direct_reply=direct_reply,
            )

        articles, doc_numbers = self.extract_entities(standalone)
        effective_filter = explicit_doc_filter.strip().upper() if explicit_doc_filter else None
        if not effective_filter and len(doc_numbers) == 1:
            effective_filter = doc_numbers[0]

        return AnalyzedQuery(
            original_query=question.strip(),
            standalone_query=standalone,
            detected_articles=articles,
            detected_doc_numbers=doc_numbers,
            effective_doc_filter=effective_filter,
            intent="legal_query",
            direct_reply="",
        )

    def plan_retrieval(
        self,
        question: str,
        history: Optional[list[ChatMessage]] = None,
        legal_catalog_summary: str = "",
        enterprise_catalog_summary: str = "",
        explicit_doc_filter: Optional[str] = None,
    ) -> AnalyzedQuery:
        """
        Để chính LLM tự quyết định: không tra cứu, tra cứu Kho 1, tra cứu Kho 2, hay cả 2 kho
        dựa trên danh mục tài liệu thực tế đang có (không hard-code từ khóa).
        """
        clean_q = question.strip()
        if not clean_q:
            return AnalyzedQuery(
                original_query="",
                standalone_query="",
                detected_articles=[],
                detected_doc_numbers=[],
                effective_doc_filter=None,
                intent="clarification_needed",
                direct_reply="Xin chào! Bạn vui lòng nhập câu hỏi cần tra cứu nhé.",
                tool_calls=[],
            )

        if self.enable_llm_router:
            history_lines = [
                f"- {'Người dùng' if m.role == 'user' else 'Trợ lý'}: {m.content.strip()[:280]}"
                for m in (history or [])[-4:]
                if m.content.strip()
            ]
            history_block = "\n".join(history_lines) if history_lines else "(Chưa có lịch sử)"
            catalog_block = (
                f"- Kho 1 (Pháp luật Việt Nam): {legal_catalog_summary or 'Các văn bản pháp luật hiện hành'}\n"
                f"- Kho 2 (Tài liệu Doanh nghiệp): {enterprise_catalog_summary or 'Chưa có tài liệu doanh nghiệp'}"
            )
            planner_user = (
                f"[DANH MỤC TÀI LIỆU HIỆN CÓ]\n{catalog_block}\n\n"
                f"[LỊCH SỬ HỘI THOẠI GẦN ĐÂY]\n{history_block}\n\n"
                f"[TIN NHẮN MỚI NHẤT CỦA NGƯỜI DÙNG]\n{clean_q}"
            )
            messages = [
                {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": planner_user},
            ]
            try:
                raw_resp = self._call_router_llm(messages)
                parsed = extract_json_object(raw_resp)
                if parsed:
                    intent_val = str(parsed.get("intent") or "general_knowledge").strip().lower()
                    direct_reply = strip_reasoning_trace(str(parsed.get("direct_reply") or ""))
                    raw_calls = parsed.get("tool_calls") or []
                    planned_calls: list[PlannedToolCall] = []

                    if isinstance(raw_calls, list):
                        for tc in raw_calls:
                            if not isinstance(tc, dict):
                                continue
                            t_name = str(tc.get("tool") or "").strip()
                            t_query = str(tc.get("query") or clean_q).strip()
                            if t_name in {"search_vietnamese_law", "search_enterprise_docs"} and t_query:
                                planned_calls.append(PlannedToolCall(tool=t_name, query=t_query))  # type: ignore[arg-type]

                    # Tương thích nếu model chỉ trả intent mà quên tool_calls
                    if not planned_calls:
                        if intent_val == "legal_query":
                            planned_calls = [PlannedToolCall(tool="search_vietnamese_law", query=clean_q)]
                        elif intent_val == "enterprise_query":
                            planned_calls = [PlannedToolCall(tool="search_enterprise_docs", query=clean_q)]
                        elif intent_val == "hybrid_legal_enterprise":
                            planned_calls = [
                                PlannedToolCall(tool="search_vietnamese_law", query=clean_q),
                                PlannedToolCall(tool="search_enterprise_docs", query=clean_q),
                            ]

                    combined_query = " | ".join(tc.query for tc in planned_calls) if planned_calls else clean_q
                    articles, doc_numbers = self.extract_entities(combined_query)
                    eff_filter = explicit_doc_filter.strip().upper() if explicit_doc_filter else (
                        doc_numbers[0] if len(doc_numbers) == 1 else None
                    )
                    return AnalyzedQuery(
                        original_query=clean_q,
                        standalone_query=combined_query,
                        detected_articles=articles,
                        detected_doc_numbers=doc_numbers,
                        effective_doc_filter=eff_filter,
                        intent=intent_val,  # type: ignore[arg-type]
                        direct_reply=direct_reply,
                        tool_calls=planned_calls,
                    )
            except Exception:
                pass

        # Fallback nếu tắt LLM Router: mặc định cho phép tra cứu cả 2 kho song song
        articles, doc_numbers = self.extract_entities(clean_q)
        eff_filter = explicit_doc_filter.strip().upper() if explicit_doc_filter else (
            doc_numbers[0] if len(doc_numbers) == 1 else None
        )
        return AnalyzedQuery(
            original_query=clean_q,
            standalone_query=clean_q,
            detected_articles=articles,
            detected_doc_numbers=doc_numbers,
            effective_doc_filter=eff_filter,
            intent="hybrid_legal_enterprise",
            direct_reply="",
            tool_calls=[
                PlannedToolCall(tool="search_vietnamese_law", query=clean_q),
                PlannedToolCall(tool="search_enterprise_docs", query=clean_q),
            ],
        )
