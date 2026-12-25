import os
from functools import lru_cache
from typing import Any, Optional

from qdrant_client import QdrantClient, models

from src.core.config import get_settings
from src.models.schemas import (
    ArticleNode,
    ClauseChunk,
    EnterpriseClauseChunk,
    EnterpriseSectionNode,
    ParentTopicUnit,
    TemplateRecord,
)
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
        self.enterprise_collection = settings.qdrant_enterprise_collection
        self.template_collection = settings.qdrant_template_collection
        self.dense_dim = dense_dim or settings.dense_vector_dim
        self.mode = settings.qdrant_mode

        if self.mode == "local":
            os.makedirs(settings.qdrant_local_path, exist_ok=True)
            self.client = QdrantClient(path=settings.qdrant_local_path)
        else:
            api_key = settings.qdrant_api_key or None
            self.client = QdrantClient(url=settings.qdrant_url, api_key=api_key)

        self._ready_collections: set[str] = set()

    def ping(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def ensure_named_collection(self, collection_name: str, index_fields: tuple[str, ...]) -> None:
        if not hasattr(self, "_ready_collections"):
            self._ready_collections = set()
        if collection_name in self._ready_collections:
            return

        if not self.client.collection_exists(collection_name):
            self.client.create_collection(
                collection_name=collection_name,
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
                for field_name in index_fields:
                    try:
                        self.client.create_payload_index(
                            collection_name=collection_name,
                            field_name=field_name,
                            field_schema=models.PayloadSchemaType.KEYWORD,
                        )
                    except Exception:
                        pass

        self._ready_collections.add(collection_name)

    def ensure_collection(self) -> None:
        self.ensure_named_collection(
            self.collection_name,
            ("level", "doc_number", "doc_id", "article_id", "parent_topic_id", "status"),
        )

    def _batch_upsert(
        self,
        points: list[models.PointStruct],
        batch_size: int = 64,
        collection_name: Optional[str] = None,
    ) -> int:
        if not points:
            return 0
        target_col = collection_name or self.collection_name
        if target_col == self.collection_name:
            self.ensure_collection()
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=target_col,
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

    # ==========================================
    # Enterprise Documents Collection (Kho 2)
    # ==========================================

    def upsert_enterprise_data(
        self,
        sections: list[EnterpriseSectionNode],
        section_dense: list[list[float]],
        section_sparse: list[dict[str, list]],
        clauses: list[EnterpriseClauseChunk],
        clause_dense: list[list[float]],
        clause_sparse: list[dict[str, list]],
        doc_meta_dict: dict[str, Any],
    ) -> int:
        self.ensure_named_collection(
            self.enterprise_collection,
            ("level", "doc_id", "doc_code", "category", "department", "section_id", "status"),
        )
        points: list[models.PointStruct] = []

        for sec, d_vec, s_vec in zip(sections, section_dense, section_sparse):
            points.append(
                models.PointStruct(
                    id=make_qdrant_uuid(f"ent_sec:{sec.node_id}"),
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(indices=s_vec["indices"], values=s_vec["values"]),
                    },
                    payload={
                        "level": "enterprise_section",
                        "section_id": sec.node_id,
                        "doc_id": sec.doc_id,
                        "doc_title": doc_meta_dict.get("title", ""),
                        "doc_code": doc_meta_dict.get("doc_code", ""),
                        "category": doc_meta_dict.get("category", ""),
                        "department": doc_meta_dict.get("department", ""),
                        "section_title": sec.title,
                        "raw_text": sec.summary_text,
                        "status": doc_meta_dict.get("status", "Đang có hiệu lực"),
                    },
                )
            )

        for cl, d_vec, s_vec in zip(clauses, clause_dense, clause_sparse):
            points.append(
                models.PointStruct(
                    id=cl.qdrant_point_id,
                    vector={
                        "dense": d_vec,
                        "sparse": models.SparseVector(indices=s_vec["indices"], values=s_vec["values"]),
                    },
                    payload={
                        "level": "enterprise_clause",
                        "clause_id": cl.node_id,
                        "section_id": cl.section_id,
                        "doc_id": cl.doc_id,
                        "doc_title": cl.doc_title,
                        "doc_code": cl.doc_code,
                        "category": cl.category,
                        "department": cl.department,
                        "section_title": cl.section_title,
                        "raw_text": cl.raw_text,
                        "status": cl.status,
                    },
                )
            )

        return self._batch_upsert(points, collection_name=self.enterprise_collection)

    def hybrid_search_enterprise(
        self,
        dense_vector: list[float],
        sparse_vector: dict[str, list],
        top_k: int = 16,
        category_filter: Optional[str] = None,
        only_active: bool = True,
    ) -> list[dict[str, Any]]:
        self.ensure_named_collection(
            self.enterprise_collection,
            ("level", "doc_id", "doc_code", "category", "department", "section_id", "status"),
        )
        must_conds: list[models.Condition] = []
        must_not_conds: list[models.Condition] = []

        if category_filter:
            must_conds.append(
                models.FieldCondition(key="category", match=models.MatchValue(value=category_filter))
            )
        if only_active:
            must_not_conds.append(
                models.FieldCondition(key="status", match=models.MatchValue(value="Hết hiệu lực (Đã bị thay thế)"))
            )

        q_filter = (
            models.Filter(must=must_conds or None, must_not=must_not_conds or None)
            if (must_conds or must_not_conds)
            else None
        )

        prefetch_limit = max(top_k * 2, 20)
        prefetches = [
            models.Prefetch(query=dense_vector, using="dense", limit=prefetch_limit, filter=q_filter)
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
                    filter=q_filter,
                )
            )

        resp = self.client.query_points(
            collection_name=self.enterprise_collection,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for pt in resp.points:
            payload = dict(pt.payload or {})
            payload["score"] = float(pt.score)
            results.append(payload)
        return results

    def delete_enterprise_doc_vectors(self, doc_id: str) -> None:
        self.ensure_named_collection(
            self.enterprise_collection,
            ("level", "doc_id", "doc_code", "category", "department", "section_id", "status"),
        )
        self.client.delete(
            collection_name=self.enterprise_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
                )
            ),
        )

    # ==========================================
    # Template Catalog Collection (Kho 3)
    # ==========================================

    def upsert_template_entry(
        self,
        tpl: TemplateRecord,
        dense_vector: list[float],
        sparse_vector: dict[str, list],
    ) -> None:
        self.ensure_named_collection(self.template_collection, ("template_id", "category"))
        point = models.PointStruct(
            id=make_qdrant_uuid(f"template:{tpl.template_id}"),
            vector={
                "dense": dense_vector,
                "sparse": models.SparseVector(indices=sparse_vector["indices"], values=sparse_vector["values"]),
            },
            payload={
                "template_id": tpl.template_id,
                "name": tpl.name,
                "category": tpl.category,
                "description": tpl.description,
            },
        )
        self._batch_upsert([point], collection_name=self.template_collection)

    def search_templates(
        self,
        dense_vector: list[float],
        sparse_vector: dict[str, list],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        self.ensure_named_collection(self.template_collection, ("template_id", "category"))
        prefetches = [models.Prefetch(query=dense_vector, using="dense", limit=max(top_k * 2, 6))]
        if sparse_vector.get("indices"):
            prefetches.append(
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vector["indices"],
                        values=sparse_vector["values"],
                    ),
                    using="sparse",
                    limit=max(top_k * 2, 6),
                )
            )
        resp = self.client.query_points(
            collection_name=self.template_collection,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [dict(pt.payload or {}, score=float(pt.score)) for pt in resp.points]

    def delete_template_vector(self, template_id: str) -> None:
        self.ensure_named_collection(self.template_collection, ("template_id", "category"))
        self.client.delete(
            collection_name=self.template_collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(key="template_id", match=models.MatchValue(value=template_id))]
                )
            ),
        )


@lru_cache
def get_qdrant_client() -> QdrantVectorClient:
    return QdrantVectorClient()
