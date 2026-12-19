import json
import re
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import httpx

from src.core.config import get_settings
from src.models.schemas import ChatMessage
from src.services.rewrite_service import DOC_NUMBER_REGEX

QueryIntent = Literal["legal_query", "chitchat", "clarification_needed", "out_of_domain"]

QUERY_ARTICLE_RE = re.compile(
    r"(?:các\s+điều|điều)\s+(\d+[a-zđ]?(?:\s*,\s*\d+[a-zđ]?)*(?:\s+(?:và|hoặc)\s+\d+[a-zđ]?)?)",
    re.IGNORECASE,
)

# Chỉ dùng khi fallback (không bật LLM Router hoặc LLM offline) - tuyệt đối không ghép theo độ dài câu ngắn
FOLLOWUP_PRONOUN_RE = re.compile(
    r"\b(trường hợp đó|trường hợp này|hành vi đó|điều này|điều đó|khoản này|khoản đó|luật này|luật đó|như vậy)\b",
    re.IGNORECASE,
)

ROUTER_SYSTEM_PROMPT = """Bạn là bộ điều phối ngữ nghĩa (Semantic Query Router & Rewriter) của hệ thống Trợ lý Pháp lý Việt Nam.
Nhiệm vụ của bạn là đọc lịch sử hội thoại gần nhất và tin nhắn MỚI NHẤT của người dùng, sau đó trả về DUY NHẤT một JSON object hợp lệ (không giải thích thêm) theo cấu trúc:
{
  "intent": "legal_query" | "chitchat" | "clarification_needed" | "out_of_domain",
  "standalone_query": "<câu truy vấn pháp lý độc lập để tìm kiếm, hoặc chuỗi rỗng>",
  "direct_reply": "<câu phản hồi trực tiếp nếu không cần tìm kiếm luật, hoặc chuỗi rỗng>"
}

Quy tắc phân loại theo ngữ nghĩa (xét đúng ý định của TIN NHẮN MỚI NHẤT, không bị cuốn theo chủ đề cũ nếu người dùng đã chuyển sang xã giao):
1. "chitchat": Tin nhắn mang tính giao tiếp xã giao (chào hỏi, cảm ơn, tạm biệt, khen/chê, hỏi thăm trợ lý là ai hoặc giúp được gì...) mà KHÔNG đặt câu hỏi pháp lý mới, kể cả khi các lượt trước vừa bàn về luật.
   - Đặt "standalone_query": ""
   - Đặt "direct_reply": Câu trả lời tiếng Việt lịch sự, tự nhiên, ngắn gọn (1-2 câu) với vai trò Trợ lý Pháp lý và sẵn sàng lắng nghe câu hỏi pháp luật tiếp theo.
2. "out_of_domain": Câu hỏi rõ ràng nằm ngoài lĩnh vực pháp luật, quy định nhà nước, quyền/nghĩa vụ, thủ tục hành chính.
   - Đặt "standalone_query": ""
   - Đặt "direct_reply": Câu trả lời lịch sự nêu rõ bạn là Trợ lý chuyên về Pháp luật Việt Nam nên chỉ hỗ trợ các vấn đề pháp lý.
3. "clarification_needed": Tin nhắn quá mơ hồ, bỏ lửng, không rõ người dùng đang muốn hỏi quy định hay tình huống pháp lý nào (và không phải câu hỏi nối tiếp hợp lý của lượt trước).
   - Đặt "standalone_query": ""
   - Đặt "direct_reply": Câu hỏi lại ngắn gọn, lịch sự để người dùng mô tả rõ hơn tình huống hoặc vấn đề pháp lý cần tra cứu.
4. "legal_query": Người dùng hỏi quy định pháp luật, tình huống pháp lý, mức phạt, thủ tục, quyền/nghĩa vụ, HOẶC đặt câu hỏi nối tiếp khai thác sâu thêm tình huống pháp lý ở lượt trước.
   - Đặt "standalone_query": Viết lại tin nhắn mới thành một câu truy vấn tiếng Việt đầy đủ chủ ngữ và bối cảnh pháp lý (nếu là câu hỏi mới độc lập thì giữ sát ý gốc; nếu là câu hỏi nối tiếp dùng đại từ thay thế thì bổ sung ngữ cảnh pháp lý từ lượt trước).
   - Đặt "direct_reply": "" """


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
class AnalyzedQuery:
    original_query: str
    standalone_query: str
    detected_articles: list[str]
    detected_doc_numbers: list[str]
    effective_doc_filter: Optional[str]
    intent: QueryIntent = "legal_query"
    direct_reply: str = ""

    @property
    def needs_retrieval(self) -> bool:
        return self.intent == "legal_query" and bool(self.standalone_query.strip())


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
                    intent_val = str(parsed.get("intent") or "legal_query").strip().lower()
                    if intent_val not in {"legal_query", "chitchat", "clarification_needed", "out_of_domain"}:
                        intent_val = "legal_query"
                    standalone = str(parsed.get("standalone_query") or "").strip()
                    direct_reply = strip_reasoning_trace(str(parsed.get("direct_reply") or ""))

                    if intent_val == "legal_query":
                        return "legal_query", (standalone or clean_q), ""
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

        if intent != "legal_query":
            return AnalyzedQuery(
                original_query=question.strip(),
                standalone_query="",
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
