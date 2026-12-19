from collections import defaultdict
from functools import lru_cache
from typing import Any, Optional

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.core.query_processor import AnalyzedQuery, LegalQueryProcessor
from src.core.reranker import LegalCrossEncoderReranker, get_reranker
from src.models.schemas import ChatMessage, RetrievedArticleContext, SearchResponse
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service


class LegalGraphRAGRetriever:
    """
    Luồng truy xuất kết hợp LLM Intent Router + Qdrant Hybrid Search + Neo4j 1-Hop + Reranker:
    1. Phân tích ý định ngữ nghĩa: nếu là xã giao / ngoài phạm vi / chưa rõ ý -> bỏ qua truy vấn DB ngay lập tức.
    2. Nếu là câu hỏi pháp lý -> tìm Top-N Khoản/Điểm trên Qdrant (Dense + Sparse BM25 RRF).
    3. Gom nhóm theo article_id & mở rộng đồ thị 1-hop trên Neo4j.
    4. Đưa qua Reranker lọc nhiễu và cắt trần Top-K Điều luật chuẩn nhất.
    """

    def __init__(
        self,
        query_processor: Optional[LegalQueryProcessor] = None,
        embedder: Optional[HybridEmbeddingService] = None,
        qdrant_client: Optional[QdrantVectorClient] = None,
        neo4j_client: Optional[Neo4jGraphClient] = None,
        reranker: Optional[LegalCrossEncoderReranker] = None,
    ):
        self.settings = get_settings()
        self.query_processor = query_processor or LegalQueryProcessor()
        self.embedder = embedder or get_embedding_service()
        self.qdrant = qdrant_client or get_qdrant_client()
        self.neo4j = neo4j_client or get_neo4j_client()
        self.reranker = reranker or get_reranker()

    def retrieve(
        self,
        query: str,
        history: Optional[list[ChatMessage]] = None,
        doc_number_filter: Optional[str] = None,
        only_active: bool = False,
        top_k: Optional[int] = None,
        expand_graph: bool = True,
        use_router: bool = True,
    ) -> tuple[AnalyzedQuery, list[RetrievedArticleContext]]:
        final_k = top_k or self.settings.final_top_k_articles
        analyzed = self.query_processor.analyze(
            question=query,
            history=history,
            explicit_doc_filter=doc_number_filter,
            use_router=use_router,
        )

        # Ngắt sớm nếu tin nhắn là chào hỏi xã giao, ngoài lĩnh vực pháp luật hoặc cần hỏi rõ thêm
        if not analyzed.needs_retrieval:
            return analyzed, []

        # 1. Qdrant Hybrid Search (lấy Top-N Khoản/Điểm)
        dense_vec, sparse_vec = self.embedder.encode_query(analyzed.standalone_query)
        clause_hits = self.qdrant.hybrid_search(
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=self.settings.search_top_k_clauses,
            doc_number_filter=doc_number_filter,
            only_active=only_active,
        )

        article_scores: dict[str, float] = {}
        matched_clauses_by_article: dict[str, list[str]] = defaultdict(list)
        qdrant_fallback_meta: dict[str, dict[str, Any]] = {}

        for hit in clause_hits:
            art_id = str(hit.get("article_id") or "")
            if not art_id:
                continue
            hit_score = float(hit.get("score") or 0.0)
            article_scores[art_id] = max(article_scores.get(art_id, 0.0), hit_score)

            raw_clause = str(hit.get("raw_text") or "").strip()
            if raw_clause and raw_clause not in matched_clauses_by_article[art_id]:
                matched_clauses_by_article[art_id].append(raw_clause)

            if art_id not in qdrant_fallback_meta:
                qdrant_fallback_meta[art_id] = hit

        # 2. Kết hợp tra cứu trực tiếp trên Neo4j nếu người dùng hỏi đích danh "Điều X"
        direct_ids: set[str] = set()
        if analyzed.detected_articles:
            direct_articles = self.neo4j.find_direct_articles(
                article_nums=analyzed.detected_articles,
                doc_number_filter=analyzed.effective_doc_filter,
            )
            for art in direct_articles:
                aid = str(art.get("node_id") or "")
                if aid:
                    direct_ids.add(aid)
                    article_scores[aid] = max(article_scores.get(aid, 0.0), 1.0)

        ordered_primary_ids = [
            aid for aid, _ in sorted(article_scores.items(), key=lambda x: x[1], reverse=True)
        ][: max(final_k * 2, 10)]

        # 3. Kéo toàn văn Điều + Mở rộng đồ thị 1-hop từ Neo4j
        graph_bundle = self.neo4j.fetch_articles_with_1hop_context(
            article_ids=ordered_primary_ids,
            expand_graph=expand_graph,
        )

        candidates: dict[str, RetrievedArticleContext] = {}

        for item in graph_bundle.get("primary", []):
            art = item["article"]
            aid = art["node_id"]
            matched_clauses = matched_clauses_by_article.get(aid, [])

            if art.get("is_oversized") and matched_clauses:
                content = f"{art['heading']}\n" + "\n".join(matched_clauses)
            else:
                content = art.get("full_text") or "\n".join(matched_clauses)

            source_kind = "direct_match" if aid in direct_ids else "vector_hybrid"
            candidates[aid] = RetrievedArticleContext(
                article_id=aid,
                doc_id=art.get("doc_id", ""),
                doc_title=art.get("doc_title", ""),
                doc_number=art.get("doc_number", ""),
                chapter_title=art.get("chapter_title", ""),
                section_title=art.get("section_title", ""),
                article_heading=art.get("heading", ""),
                content=content,
                status=art.get("status", "Đang có hiệu lực"),
                score=article_scores.get(aid, 0.5),
                retrieval_source=source_kind,  # type: ignore[arg-type]
                amended_by=item.get("amended_by", []),
                guided_by=item.get("guided_by", []),
                matched_clauses=matched_clauses,
            )

        for aid in ordered_primary_ids:
            if aid not in candidates and aid in qdrant_fallback_meta:
                meta = qdrant_fallback_meta[aid]
                matched_clauses = matched_clauses_by_article.get(aid, [])
                candidates[aid] = RetrievedArticleContext(
                    article_id=aid,
                    doc_id=str(meta.get("doc_id") or ""),
                    doc_title=str(meta.get("doc_title") or ""),
                    doc_number=str(meta.get("doc_number") or ""),
                    chapter_title=str(meta.get("chapter_title") or ""),
                    section_title=str(meta.get("section_title") or ""),
                    article_heading=str(meta.get("article_heading") or ""),
                    content="\n".join(matched_clauses),
                    status=str(meta.get("status") or "Đang có hiệu lực"),
                    score=article_scores.get(aid, 0.0),
                    retrieval_source="vector_hybrid",
                    matched_clauses=matched_clauses,
                )

        for ref_item in graph_bundle.get("referenced", []):
            art = ref_item["article"]
            aid = art["node_id"]
            if aid in candidates:
                existing = candidates[aid]
                merged_refs = sorted(set(existing.referenced_from + ref_item.get("referenced_from", [])))
                candidates[aid] = existing.model_copy(update={"referenced_from": merged_refs})
                continue

            if only_active and art.get("status") == "Hết hiệu lực":
                continue

            candidates[aid] = RetrievedArticleContext(
                article_id=aid,
                doc_id=art.get("doc_id", ""),
                doc_title=art.get("doc_title", ""),
                doc_number=art.get("doc_number", ""),
                chapter_title=art.get("chapter_title", ""),
                section_title=art.get("section_title", ""),
                article_heading=art.get("heading", ""),
                content=art.get("full_text", ""),
                status=art.get("status", "Đang có hiệu lực"),
                score=0.35,
                retrieval_source=ref_item.get("source_type", "graph_reference"),
                referenced_from=ref_item.get("referenced_from", []),
            )

        # 4. Rerank, lọc nhiễu và cắt trần cứng Top-K Điều luật
        final_contexts = self.reranker.rerank(
            query=analyzed.standalone_query,
            candidates=list(candidates.values()),
            top_k=final_k,
        )
        return analyzed, final_contexts

    def search(
        self,
        query: str,
        doc_number_filter: Optional[str] = None,
        only_active: bool = False,
        top_k: int = 5,
        expand_graph: bool = True,
    ) -> SearchResponse:
        analyzed, contexts = self.retrieve(
            query=query,
            doc_number_filter=doc_number_filter,
            only_active=only_active,
            top_k=top_k,
            expand_graph=expand_graph,
            use_router=False,
        )
        return SearchResponse(
            query=query,
            detected_articles=analyzed.detected_articles,
            detected_doc_numbers=analyzed.detected_doc_numbers,
            results=contexts,
        )


@lru_cache
def get_retriever() -> LegalGraphRAGRetriever:
    return LegalGraphRAGRetriever()
