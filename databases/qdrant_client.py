import os
from functools import lru_cache
from typing import Any, Optional

from qdrant_client import QdrantClient, models

from src.core.config import get_settings
from src.models.schemas import ClauseChunk


class QdrantVectorClient:
    """
    Quản lý Vector Store trên Qdrant hỗ trợ Hybrid Search (Dense + Sparse BM25 với RRF Fusion).
    Hỗ trợ cả chế độ Server (Docker/Cloud) lẫn chế độ Local Disk (databases/qdrant_data).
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

            # Đánh Payload Index cho các trường lọc phổ biến (trên Qdrant Server)
            if self.mode == "server":
                for field_name in ("doc_number", "doc_id", "article_id", "status"):
                    try:
                        self.client.create_payload_index(
                            collection_name=self.collection_name,
                            field_name=field_name,
                            field_schema=models.PayloadSchemaType.KEYWORD,
                        )
                    except Exception:
                        pass

        self._collection_ready = True

    def upsert_clauses(
        self,
        clauses: list[ClauseChunk],
        dense_vectors: list[list[float]],
        sparse_vectors: list[dict[str, list]],
        batch_size: int = 64,
    ) -> int:
        if not clauses:
            return 0

        self.ensure_collection()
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
                        "clause_id": clause.node_id,
                        "article_id": clause.article_id,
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

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )

        return len(points)

    def hybrid_search(
        self,
        dense_vector: list[float],
        sparse_vector: dict[str, list],
        top_k: int = 20,
        doc_number_filter: Optional[str] = None,
        only_active: bool = False,
    ) -> list[dict[str, Any]]:
        self.ensure_collection()

        must_conditions: list[models.Condition] = []
        must_not_conditions: list[models.Condition] = []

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

        query_filter = (
            models.Filter(
                must=must_conditions or None,
                must_not=must_not_conditions or None,
            )
            if (must_conditions or must_not_conditions)
            else None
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
