import os
from functools import lru_cache
from typing import Any, Optional

from qdrant_client import QdrantClient, models

from src.core.config import get_settings
from src.models.schemas import ArticleNode, ClauseChunk, ParentTopicUnit
from src.services.chunking_service import make_qdrant_uuid


class QdrantVectorClient:
    """
    Quản lý Vector Store Đa tầng trên Qdrant:
    - level='clause': Vector từng Khoản/Điểm (Bottom-Up Retrieval)
    - level='parent_topic': Vector hồ sơ tổng quan từng Mục/Chương (Top-Down Retrieval & Học ALIGNED_TOPIC)
    - level='article_summary': Vector tổng quan từng Điều (phục vụ Học cạnh ELABORATES liên văn bản)
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        dense_dim: Optional[int] = None,
    ):
        settings = get_settings()
        self.collection_name = collection_name or settings.qdrant_collection
        self.dense_dim = dense_dim or settings.dense_vector_dim
        self.mode = settings.qdrant_mode

        if self.mode == "local":
            os.makedirs(settings.qdrant_local_path, exist_ok=True)
            self.client = QdrantClient(path=settings.qdrant_local_path)
        else:
            api_key = settings.qdrant_api_key or None
            self.client = QdrantClient(url=settings.qdrant_url, api_key=api_key)

        self._collection_ready = False

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_collection(self) -> None:
        if self._collection_ready:
            return

        exists = self.client.collection_exists(self.collection_name)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "dense": models.VectorParams(
                        size=self.dense_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

            if self.mode == "server":
                for field_name in ("level", "doc_number", "doc_id", "article_id", "parent_topic_id", "status"):
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=field_name,
                            field_schema=models.PayloadSchemaType.KEYWORD,
                        )
                    except Exception:
                        pass

        self._collection_ready = True

    def _batch_upsert(self, points: list[models.PointStruct], batch_size: int = 64) -> int:
        if not points:
            return 0
        self.ensure_collection()
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )
        return len(points)

    def upsert_clauses(
        self,
        clauses: list[ClauseChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list]],
        batch_size: int = 64,
    ) -> int:
        points: list[models.PointStruct] = []
        for clause, dense_vec, sparse_vec in zip(clauses, dense_vectors, sparse_vectors):
            points.append(
                models.PointStruct(
                    id=clause.qdrant_point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_vec["indices"],
                            values=sparse_vec["values"],
                        ),
                    },
                    payload={
                        "level": "clause",
                        "clause_id": clause.node_id,
                        "article_id": clause.article_id,
                        "parent_topic_id": clause.parent_topic_id,
                        "doc_id": clause.doc_id,
                        "doc_number": clause.doc_number,
                        "doc_title": clause.doc_title,
                        "chapter_title": clause.chapter_title,
                        "section_title": clause.section_title,
                        "article_heading": clause.article_heading,
                        "clause_label": clause.clause_label,
                        "raw_text": clause.raw_text,
                        "status": clause.status,
                    },
                )
            )
        return self._batch_upsert(points, batch_size=batch_size)

    def upsert_parent_topics(
        self,
        parent_topics: list[ParentTopicUnit],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list]],
        batch_size: int = 64,
    ) -> int:
        points: list[models.PointStruct] = []
        for pt, dense_vec, sparse_vec in zip(parent_topics, dense_vectors, sparse_vectors):
            points.append(
                models.PointStruct(
                    id=pt.qdrant_point_id,
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_vec["indices"],
                            values=sparse_vec["values"],
                        ),
                    },
                    payload={
                        "level": "parent_topic",
                        "parent_topic_id": pt.node_id,
                        "node_label": pt.node_label,
                        "doc_id": pt.doc_id,
                        "doc_number": pt.doc_number,
                        "doc_title": pt.doc_title,
                        "title": pt.title,
                        "raw_text": pt.summary_text,
                        "child_article_ids": pt.child_article_ids,
                        "status": pt.status,
                    },
                )
            )
        return self._batch_upsert(points, batch_size=batch_size)

    def upsert_article_summaries(
        self,
        articles: list[ArticleNode],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list]],
        batch_size: int = 64,
    ) -> int:
        points: list[models.PointStruct] = []
        for art, dense_vec, sparse_vec in zip(articles, dense_vectors, sparse_vectors):
            parent_topic_id = art.section_id or art.chapter_id or ""
            points.append(
                models.PointStruct(
                    id=make_qdrant_uuid(f"article_summary:{art.node_id}"),
                    vector={
                        "dense": dense_vec,
                        "sparse": models.SparseVector(
                            indices=sparse_vec["indices"],
                            values=sparse_vec["values"],
                        ),
                    },
                    payload={
                        "level": "article_summary",
                        "article_id": art.node_id,
                        "parent_topic_id": parent_topic_id,
                        "doc_id": art.doc_id,
                        "doc_number": art.doc_number,
                        "doc_title": art.doc_title,
                        "article_heading": art.heading,
                        "status": art.status,
                    },
                )
            )
        return self._batch_upsert(points, batch_size=batch_size)

    def find_cross_doc_similar_parents(
        self,
        dense_vector: list[float],
        exclude_doc_id: str,
        min_score: float = 0.78,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """Tìm các Chương/Mục của văn bản KHÁC có cùng chủ đề ngữ nghĩa để tự học cạnh [:ALIGNED_TOPIC]."""
        self.ensure_collection()
        q_filter = models.Filter(
            must=[models.FieldCondition(key="level", match=models.MatchValue(value="parent_topic"))],
            must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=exclude_doc_id))],
        )
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using="dense",
            query_filter=q_filter,
            score_threshold=min_score,
            limit=limit,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            results.append(payload)
        return results

    def find_cross_doc_similar_articles(
        self,
        dense_vector: list[float],
        exclude_doc_id: str,
        candidate_parent_ids: Optional[list[str]] = None,
        candidate_doc_ids: Optional[list[str]] = None,
        min_score: float = 0.76,
        limit: int = 2,
    ) -> list[dict[str, Any]]:
        """
        Tìm các Điều thuộc văn bản KHÁC (trong phạm vi các Chương/Mục đã khớp chủ đề hoặc văn bản hướng dẫn)
        để tự học cạnh [:ELABORATES].
        """
        self.ensure_collection()
        must_conds: list[models.Condition] = [
            models.FieldCondition(key="level", match=models.MatchValue(value="article_summary"))
        ]

        scope_should: list[models.Condition] = []
        if candidate_parent_ids:
            scope_should.append(
                models.FieldCondition(key="parent_topic_id", match=models.MatchAny(any=candidate_parent_ids))
            )
        if candidate_doc_ids:
            scope_should.append(
                models.FieldCondition(key="doc_id", match=models.MatchAny(any=candidate_doc_ids))
            )
        if scope_should:
            must_conds.append(models.Filter(should=scope_should))

        q_filter = models.Filter(
            must=must_conds,
            must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=exclude_doc_id))],
        )
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vector,
            using="dense",
            query_filter=q_filter,
            score_threshold=min_score,
            limit=limit,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            results.append(payload)
        return results

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: dict[str, list],
        top_k: int = 20,
        doc_number_filter: Optional[str] = None,
        only_active: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Hybrid Search (Dense + Sparse BM25 RRF) trên cả 2 tầng:
        - 'clause' (Khoản/Điểm chi tiết - Bottom-Up)
        - 'parent_topic' (Hồ sơ Mục/Chương - Top-Down cho câu hỏi tổng quan)
        """
        self.ensure_collection()

        must_conditions: list[models.Condition] = []
        must_not_conditions: list[models.Condition] = [
            models.FieldCondition(key="level", match=models.MatchValue(value="article_summary"))
        ]

        if doc_number_filter:
            must_conditions.append(
                models.FieldCondition(
                    key="doc_number",
                    match=models.MatchValue(value=doc_number_filter.strip().upper()),
                )
            )

        if only_active:
            must_not_conditions.append(
                models.FieldCondition(
                    key="status",
                    match=models.MatchValue(value="Hết hiệu lực"),
                )
            )

        query_filter = models.Filter(
            must=must_conditions or None,
            must_not=must_not_conditions or None,
        )

        prefetch_limit = max(top_k * 2, 24)
        prefetches = [
            models.Prefetch(
                query=dense_vector,
                using="dense",
                limit=prefetch_limit,
                filter=query_filter,
            )
        ]

        if sparse_vector.get("indices"):
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector["indices"],
                        values=sparse_vector["values"],
                    ),
                    using="sparse",
                    limit=prefetch_limit,
                    filter=query_filter,
                )
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for pt in response.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            results.append(payload)

        return results


@lru_cache
def get_qdrant_client() -> QdrantVectorClient:
    return QdrantVectorClient()
