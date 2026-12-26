import os
from functools import lru_cache
from typing import Any, Optional

from src.core.config import get_settings
from src.models.schemas import RetrievedArticleContext


class LegalCrossEncoderReranker:
    """
    Chấm điểm lại (Rerank) tập ứng viên gồm cả Điều tra cứu chính lẫn Điều mở rộng từ Neo4j 1-hop:
    - Loại bỏ các Điều nhiễu có điểm liên quan quá thấp (< min_score).
    - Khóa trần cứng Top-K Điều luật chuẩn xác nhất trước khi đưa vào LLM.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: Optional[bool] = None,
        cache_folder: Optional[str] = None,
        min_score: Optional[float] = None,
    ):
        settings = get_settings()
        self.enabled = settings.enable_reranker if enabled is None else enabled
        self.model_name = model_name or settings.reranker_model_name
        self.cache_folder = cache_folder or settings.model_cache_dir
        self.min_score = settings.reranker_min_score if min_score is None else min_score
        self._model: Any = None
        self._load_failed = False

    def _get_model(self) -> Any:
        if not self.enabled or self._load_failed:
            return None
        if self._model is None:
            try:
                import torch
                from sentence_transformers import CrossEncoder

                os.makedirs(self.cache_folder, exist_ok=True)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = CrossEncoder(
                    self.model_name,
                    device=device,
                    max_length=512,
                )
            except Exception:
                self._load_failed = True
                self._model = None
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedArticleContext],
        top_k: int = 5,
    ) -> list[RetrievedArticleContext]:
        if not candidates:
            return []

        model = self._get_model()
        if model is None:
            priority = {
                "direct_match": 0.30,
                "graph_amendment": 0.25,
                "vector_hybrid": 0.12,
                "semantic_elaboration": 0.10,
                "graph_reference": 0.08,
                "sibling_adjacent": 0.06,
                "parent_top_down": 0.05,
            }
            ranked = sorted(
                candidates,
                key=lambda c: c.score + priority.get(c.retrieval_source, 0.0),
                reverse=True,
            )
            return ranked[:top_k]

        pairs: list[tuple[str, str]] = []
        for cand in candidates:
            matched_prefix = ""
            if cand.matched_clauses:
                matched_prefix = "\n".join(cand.matched_clauses[:3]) + "\n---\n"
            body = f"{matched_prefix}{cand.content}"[:1600]
            snippet = f"[{cand.doc_title} ({cand.doc_number}) | {cand.article_heading}]\n{body}"
            pairs.append((query, snippet))

        import torch

        raw_scores = model.predict(pairs, activation_fn=torch.nn.Identity())

        bonus_map = {
            "direct_match": 0.35,
            "graph_amendment": 0.30,
            "semantic_elaboration": 0.12,
            "graph_reference": 0.08,
            "sibling_adjacent": 0.06,
            "parent_top_down": 0.05,
            "vector_hybrid": 0.0,
        }

        rescored: list[RetrievedArticleContext] = []
        for cand, s in zip(candidates, raw_scores):
            raw_val = float(s)
            # Lọc bỏ các điều luật hoàn toàn không liên quan (trừ khi người dùng hỏi đích danh số Điều đó)
            if raw_val < self.min_score and cand.retrieval_source != "direct_match":
                continue
            status_penalty = -1.5 if str(cand.status or "").strip().lower() == "hết hiệu lực" else 0.0
            adjusted = raw_val + bonus_map.get(cand.retrieval_source, 0.0) + status_penalty
            rescored.append(cand.model_copy(update={"score": round(adjusted, 4)}))

        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored[:top_k]

    def rerank_enterprise_contexts(
        self,
        query: str,
        enterprise_contexts: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Chấm điểm lại các Đề mục Doanh nghiệp (Kho 2) bằng chính Cross-Encoder để lọc nhiễu khi dữ liệu lớn."""
        if not enterprise_contexts:
            return []

        model = self._get_model()
        if model is None:
            ranked = sorted(enterprise_contexts, key=lambda c: float(c.get("score") or 0.0), reverse=True)
            return ranked[:top_k]

        pairs = [
            (
                query,
                f"[{c.get('doc_title', '')} ({c.get('category', '')}) | {c.get('section_title', '')}]\n"
                f"{str(c.get('content', ''))[:1500]}",
            )
            for c in enterprise_contexts
        ]
        import torch

        raw_scores = model.predict(pairs, activation_fn=torch.nn.Identity())

        rescored: list[dict[str, Any]] = []
        for ctx, s in zip(enterprise_contexts, raw_scores):
            raw_val = float(s)
            if raw_val < self.min_score:
                continue
            updated = dict(ctx)
            updated["score"] = round(raw_val, 4)
            rescored.append(updated)

        rescored.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
        return rescored[:top_k]


@lru_cache
def get_reranker() -> LegalCrossEncoderReranker:
    return LegalCrossEncoderReranker()
