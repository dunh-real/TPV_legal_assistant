from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import Any, Literal, Optional

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.postgres_client import PostgresMetadataClient, get_postgres_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.query_processor import AnalyzedQuery, LegalQueryProcessor
from src.core.reranker import LegalCrossEncoderReranker, get_reranker
from src.core.retriever import LegalGraphRAGRetriever, get_retriever
from src.models.schemas import ChatMessage, MultiSourceCitation, RetrievedArticleContext
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service


class MultiSourceRetriever:
    """
    Bộ truy xuất Đa nguồn:
    - Kho 1 (Văn bản Pháp luật): LegalGraphRAGRetriever (Qdrant + Neo4j 4-pillar Graph + Reranker)
    - Kho 2 (Tài liệu Doanh nghiệp): Qdrant 'enterprise_documents' + Neo4j (:EnterpriseDoc -> :EnterpriseSection)
    - Kho 3 (Template Catalog): Gợi ý mẫu văn bản khi intent == 'draft_from_template'
    """

    def __init__(
        self,
        legal_retriever: Optional[LegalGraphRAGRetriever] = None,
        query_processor: Optional[LegalQueryProcessor] = None,
        embedder: Optional[HybridEmbeddingService] = None,
        qdrant: Optional[QdrantVectorClient] = None,
        neo4j: Optional[Neo4jGraphClient] = None,
        postgres: Optional[PostgresMetadataClient] = None,
        reranker: Optional[LegalCrossEncoderReranker] = None,
    ):
        self.legal_retriever = legal_retriever or get_retriever()
        self.query_processor = query_processor or self.legal_retriever.query_processor
        self.embedder = embedder or get_embedding_service()
        self.qdrant = qdrant or get_qdrant_client()
        self.neo4j = neo4j or get_neo4j_client()
        self.postgres = postgres or get_postgres_client()
        self.reranker = reranker or get_reranker()

    def retrieve_enterprise_contexts(
        self,
        query: str,
        category_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Truy xuất Kho 2 (Tài liệu Doanh nghiệp) kết hợp Qdrant Hybrid + Neo4j Parent Section."""
        dense_vec, sparse_vec = self.embedder.encode_query(query)
        hits = self.qdrant.hybrid_search_enterprise(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=max(top_k * 3, 12),
            category_filter=category_filter,
            only_active=True,
        )
        if not hits:
            return []

        section_scores: dict[str, float] = {}
        matched_clauses_by_sec: dict[str, list[str]] = defaultdict(list)
        fallback_by_sec: dict[str, dict[str, Any]] = {}

        for h in hits:
            sid = str(h.get("section_id") or "")
            if not sid:
                continue
            sc = float(h.get("score") or 0.0)
            section_scores[sid] = max(section_scores.get(sid, 0.0), sc)
            raw_txt = str(h.get("raw_text") or "").strip()
            if raw_txt and raw_txt not in matched_clauses_by_sec[sid]:
                matched_clauses_by_sec[sid].append(raw_txt)
            if sid not in fallback_by_sec:
                fallback_by_sec[sid] = h

        ordered_sids = [
            sid for sid, _ in sorted(section_scores.items(), key=lambda x: x[1], reverse=True)
        ][: max(top_k * 2, 8)]

        neo4j_sections = {
            item["section"]["node_id"]: item
            for item in self.neo4j.fetch_enterprise_hierarchical_context(ordered_sids)
        }

        contexts: list[dict[str, Any]] = []
        for sid in ordered_sids:
            if sid in neo4j_sections:
                item = neo4j_sections[sid]
                sec = item["section"]
                doc = item["doc"]
                full_text = sec.get("full_text") or "\n".join(matched_clauses_by_sec.get(sid, []))
                contexts.append(
                    {
                        "doc_id": doc.get("doc_id", ""),
                        "doc_title": doc.get("title", ""),
                        "doc_code": doc.get("doc_code", ""),
                        "category": doc.get("category", ""),
                        "department": doc.get("department", ""),
                        "version": doc.get("version", "1.0"),
                        "section_id": sid,
                        "section_title": sec.get("title", ""),
                        "status": doc.get("status", "Đang có hiệu lực"),
                        "superseded_by": item.get("superseded_by", []),
                        "amended_by": item.get("amended_by", []),
                        "content": full_text[:3000],
                        "score": section_scores.get(sid, 0.0),
                        "matched_excerpt": (matched_clauses_by_sec.get(sid) or [""])[0][:300],
                    }
                )
            elif sid in fallback_by_sec:
                fb = fallback_by_sec[sid]
                contexts.append(
                    {
                        "doc_id": str(fb.get("doc_id") or ""),
                        "doc_title": str(fb.get("doc_title") or ""),
                        "doc_code": str(fb.get("doc_code") or ""),
                        "category": str(fb.get("category") or ""),
                        "department": str(fb.get("department") or ""),
                        "version": "1.0",
                        "section_id": sid,
                        "section_title": str(fb.get("section_title") or ""),
                        "status": str(fb.get("status") or "Đang có hiệu lực"),
                        "superseded_by": [],
                        "amended_by": [],
                        "content": "\n".join(matched_clauses_by_sec.get(sid, []))[:3000],
                        "score": section_scores.get(sid, 0.0),
                        "matched_excerpt": (matched_clauses_by_sec.get(sid) or [""])[0][:300],
                    }
                )

        return self.reranker.rerank_enterprise_contexts(
            query=query,
            enterprise_contexts=contexts,
            top_k=top_k,
        )

    def _build_live_catalog_summaries(self) -> tuple[str, str]:
        """Lấy động danh mục tài liệu hiện có ở Kho 1 & Kho 2 (không hard-code)."""
        legal_summary = ""
        ent_summary = ""
        try:
            legal_docs = self.neo4j.list_documents()
            if legal_docs:
                legal_summary = ", ".join(
                    f"{d.get('title', '')} ({d.get('number', '')})" for d in legal_docs[:15]
                )
        except Exception:
            pass
        try:
            ent_docs = self.postgres.list_enterprise_docs()
            if ent_docs:
                ent_summary = ", ".join(
                    f"{d.title} [{d.category}]" for d in ent_docs[:15] if "Hết hiệu lực" not in d.status
                )
        except Exception:
            pass
        return legal_summary, ent_summary

    def retrieve_multi_source(
        self,
        question: str,
        history: Optional[list[ChatMessage]] = None,
        knowledge_scope: Literal["auto", "legal", "enterprise", "general"] = "auto",
        doc_number_filter: Optional[str] = None,
        enterprise_category_filter: Optional[str] = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        clean_q = question.strip()

        # 1. Nếu người dùng chọn thủ công nguồn trên UI
        if knowledge_scope == "general":
            analyzed = AnalyzedQuery(
                original_query=clean_q,
                standalone_query=clean_q,
                detected_articles=[],
                detected_doc_numbers=[],
                effective_doc_filter=None,
                intent="general_knowledge",
                direct_reply="",
                tool_calls=[],
            )
            return {
                "analyzed": analyzed,
                "scope_used": "general",
                "legal_contexts": [],
                "enterprise_contexts": [],
                "suggested_templates": [],
            }

        if knowledge_scope == "legal":
            analyzed = AnalyzedQuery(
                original_query=clean_q,
                standalone_query=clean_q,
                detected_articles=[],
                detected_doc_numbers=[],
                effective_doc_filter=doc_number_filter,
                intent="legal_query",
            )
            _, legal_contexts = self.legal_retriever.retrieve(
                query=clean_q,
                history=history,
                doc_number_filter=doc_number_filter,
                top_k=top_k,
                expand_graph=True,
                use_router=False,
            )
            return {
                "analyzed": analyzed,
                "scope_used": "legal",
                "legal_contexts": legal_contexts,
                "enterprise_contexts": [],
                "suggested_templates": [],
            }

        if knowledge_scope == "enterprise":
            analyzed = AnalyzedQuery(
                original_query=clean_q,
                standalone_query=clean_q,
                detected_articles=[],
                detected_doc_numbers=[],
                effective_doc_filter=None,
                intent="enterprise_query",
            )
            enterprise_contexts = self.retrieve_enterprise_contexts(
                query=clean_q,
                category_filter=enterprise_category_filter,
                top_k=top_k,
            )
            return {
                "analyzed": analyzed,
                "scope_used": "enterprise",
                "legal_contexts": [],
                "enterprise_contexts": enterprise_contexts,
                "suggested_templates": [],
            }

        # 2. Chế độ 'auto': LLM tự quyết định có cần tra cứu không, tra cứu Kho 1, Kho 2 hay cả 2
        legal_cat, ent_cat = self._build_live_catalog_summaries()
        analyzed = self.query_processor.plan_retrieval(
            question=clean_q,
            history=history,
            legal_catalog_summary=legal_cat,
            enterprise_catalog_summary=ent_cat,
            explicit_doc_filter=doc_number_filter,
        )

        planned_calls = analyzed.tool_calls or []
        law_calls = [c for c in planned_calls if c.tool == "search_vietnamese_law"][:3]
        ent_call = next((c for c in planned_calls if c.tool == "search_enterprise_docs"), None)

        if not law_calls and not ent_call:
            scope_used = (
                "chitchat"
                if analyzed.intent == "chitchat"
                else ("clarification" if analyzed.intent == "clarification_needed" else "general")
            )
            return {
                "analyzed": analyzed,
                "scope_used": scope_used,
                "legal_contexts": [],
                "enterprise_contexts": [],
                "suggested_templates": [],
            }

        def _run_legal_subqueries() -> list[RetrievedArticleContext]:
            if len(law_calls) == 1:
                _, ctxs = self.legal_retriever.retrieve(
                    query=law_calls[0].query,
                    history=None,
                    doc_number_filter=doc_number_filter,
                    top_k=top_k,
                    expand_graph=True,
                    use_router=False,
                )
                return ctxs

            per_call_k = max(5, top_k)
            all_lists: list[list[RetrievedArticleContext]] = []
            with ThreadPoolExecutor(max_workers=len(law_calls)) as sub_pool:
                futs = [
                    sub_pool.submit(
                        self.legal_retriever.retrieve,
                        query=lc.query,
                        history=None,
                        doc_number_filter=doc_number_filter,
                        top_k=per_call_k,
                        expand_graph=True,
                        use_router=False,
                    )
                    for lc in law_calls
                ]
                for f in futs:
                    _, ctxs = f.result()
                    all_lists.append(ctxs)

            # Hợp nhất theo vòng tròn (round-robin) để mỗi hành vi đều có điều luật đại diện, loại trùng theo article_id
            merged: dict[str, RetrievedArticleContext] = {}
            max_len = max((len(lst) for lst in all_lists), default=0)
            max_total = max(top_k, min(len(law_calls) * 4, 12))
            for i in range(max_len):
                for lst in all_lists:
                    if i >= len(lst):
                        continue
                    ctx = lst[i]
                    if ctx.article_id not in merged or ctx.score > merged[ctx.article_id].score:
                        merged[ctx.article_id] = ctx
                if len(merged) >= max_total:
                    break
            return list(merged.values())[:max_total]

        legal_contexts: list[RetrievedArticleContext] = []
        enterprise_contexts: list[dict[str, Any]] = []

        if law_calls and ent_call:
            scope_used = "hybrid"
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_legal = pool.submit(_run_legal_subqueries)
                fut_ent = pool.submit(
                    self.retrieve_enterprise_contexts,
                    query=ent_call.query,
                    category_filter=enterprise_category_filter,
                    top_k=top_k,
                )
                legal_contexts = fut_legal.result()
                enterprise_contexts = fut_ent.result()
        elif law_calls:
            scope_used = "legal"
            legal_contexts = _run_legal_subqueries()
        else:
            scope_used = "enterprise"
            enterprise_contexts = self.retrieve_enterprise_contexts(
                query=ent_call.query,  # type: ignore[union-attr]
                category_filter=enterprise_category_filter,
                top_k=top_k,
            )

        return {
            "analyzed": analyzed,
            "scope_used": scope_used,
            "legal_contexts": legal_contexts,
            "enterprise_contexts": enterprise_contexts,
            "suggested_templates": [],
        }

    @staticmethod
    def build_citations(
        legal_contexts: list[RetrievedArticleContext],
        enterprise_contexts: list[dict[str, Any]],
    ) -> list[MultiSourceCitation]:
        citations: list[MultiSourceCitation] = []
        for ctx in legal_contexts:
            citations.append(
                MultiSourceCitation(
                    source_type="LAW",
                    source_id=ctx.article_id,
                    title=ctx.doc_title,
                    code_or_number=ctx.doc_number,
                    heading=ctx.article_heading,
                    status=ctx.status,
                    retrieval_source=ctx.retrieval_source,
                    excerpt=ctx.content[:280],
                )
            )
        for ent in enterprise_contexts:
            citations.append(
                MultiSourceCitation(
                    source_type="ENTERPRISE",
                    source_id=ent.get("section_id") or ent.get("doc_id", ""),
                    title=ent.get("doc_title", ""),
                    code_or_number=ent.get("doc_code") or f"v{ent.get('version', '1.0')}",
                    heading=ent.get("section_title", ""),
                    status=ent.get("status", "Đang có hiệu lực"),
                    retrieval_source="enterprise_graph_rag",
                    excerpt=ent.get("matched_excerpt") or ent.get("content", "")[:280],
                )
            )
        return citations


@lru_cache
def get_multi_source_retriever() -> MultiSourceRetriever:
    return MultiSourceRetriever()
