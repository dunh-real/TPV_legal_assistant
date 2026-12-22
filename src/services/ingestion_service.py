from collections import defaultdict
from pathlib import Path
from typing import Optional

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.models.schemas import (
    ChunkingResult,
    IngestMetadataOverride,
    IngestResponse,
    SemanticGraphEdge,
)
from src.services.chunking_service import ChunkingService
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service
from src.services.rewrite_service import slugify_identifier

SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx", ".pdf"}


class LegalIngestionService:
    """
    Pipeline tự nạp dữ liệu (Self-Ingestion) & Học Đồ thị Pháp lý Đa tầng:
    1. Chuẩn hóa văn bản (.txt / .md / .docx / .pdf) -> Chunking Đa tầng (Cha Chương/Mục, NEXT_ARTICLE, LegalConcept).
    2. Ghi cấu trúc phân cấp, khái niệm chuẩn và tham chiếu Regex vào Neo4j.
    3. Tạo Hybrid Vector cho cả 3 mức (Clause, ParentTopic, ArticleSummary) lưu vào Qdrant.
    4. Tự học cạnh ngữ nghĩa liên văn bản:
       - [:ALIGNED_TOPIC] giữa các Chương/Mục cùng chủ đề của Luật <-> Nghị định/Thông tư.
       - [:ELABORATES] giữa các Điều hướng dẫn chi tiết nằm bên trong các Chương/Mục đã khớp.
    """

    def __init__(
        self,
        chunker: Optional[ChunkingService] = None,
        embedder: Optional[HybridEmbeddingService] = None,
        neo4j_client: Optional[Neo4jGraphClient] = None,
        qdrant_client: Optional[QdrantVectorClient] = None,
    ):
        self.settings = get_settings()
        self.chunker = chunker or ChunkingService()
        self.embedder = embedder or get_embedding_service()
        self.neo4j = neo4j_client or get_neo4j_client()
        self.qdrant = qdrant_client or get_qdrant_client()

    def ingest_file(
        self,
        file_path: str | Path,
        override: Optional[IngestMetadataOverride] = None,
        batch_size: int = 32,
    ) -> IngestResponse:
        path = Path(file_path)
        chunking_result = self.chunker.process_file(path, override=override)

        # 1. Ghi cấu trúc đa tầng, chuỗi NEXT_ARTICLE, LegalConcept & tham chiếu vào Neo4j
        self.neo4j.upsert_chunking_result(chunking_result)

        # 2. Tạo Hybrid Vectors cho tầng Lá (Clauses)
        clause_texts = [c.embedding_text for c in chunking_result.clauses]
        clause_dense, clause_sparse = self.embedder.encode_documents(clause_texts, batch_size=batch_size)
        self.qdrant.upsert_clauses(
            clauses=chunking_result.clauses,
            dense_vectors=clause_dense,
            sparse_vectors=clause_sparse,
        )

        # 3. Tạo Hybrid Vectors cho tầng Cha (ParentTopic: Section / Chapter)
        parent_dense: list[list[float]] = []
        if chunking_result.parent_topics:
            parent_texts = [pt.embedding_text for pt in chunking_result.parent_topics]
            parent_dense, parent_sparse = self.embedder.encode_documents(parent_texts, batch_size=batch_size)
            self.qdrant.upsert_parent_topics(
                parent_topics=chunking_result.parent_topics,
                dense_vectors=parent_dense,
                sparse_vectors=parent_sparse,
            )

        # 4. Tạo Vectors tổng quan cấp Điều (ArticleSummary) để phục vụ học cạnh ELABORATES chính xác
        art_dense: list[list[float]] = []
        if chunking_result.articles:
            art_summary_texts = [
                f"[{art.doc_title} ({art.doc_number}) | {art.chapter_title} | {art.section_title} | {art.heading}]\n"
                f"{art.full_text[:650]}"
                for art in chunking_result.articles
            ]
            art_dense, art_sparse = self.embedder.encode_documents(art_summary_texts, batch_size=batch_size)
            self.qdrant.upsert_article_summaries(
                articles=chunking_result.articles,
                dense_vectors=art_dense,
                sparse_vectors=art_sparse,
            )

        # 5. Tự học cạnh ngữ nghĩa liên văn bản (ALIGNED_TOPIC cấp Cha & ELABORATES cấp Điều)
        learned_edges_count = 0
        if self.settings.enable_semantic_cross_linking:
            semantic_edges = self._learn_cross_document_edges(
                chunking_result=chunking_result,
                parent_dense_vecs=parent_dense,
                article_dense_vecs=art_dense,
            )
            learned_edges_count = self.neo4j.upsert_semantic_edges(semantic_edges)

        doc = chunking_result.document
        return IngestResponse(
            doc_id=doc.doc_id,
            title=doc.title,
            number=doc.number,
            chapters_count=len(chunking_result.chapters),
            sections_count=len(chunking_result.sections),
            parent_topics_count=len(chunking_result.parent_topics),
            articles_count=len(chunking_result.articles),
            clauses_count=len(chunking_result.clauses),
            concepts_count=len(chunking_result.concepts),
            relations_count=len(chunking_result.relations) + len(chunking_result.next_article_edges),
            learned_semantic_edges_count=learned_edges_count,
            source_file=str(path),
        )

    def _learn_cross_document_edges(
        self,
        chunking_result: ChunkingResult,
        parent_dense_vecs: list[list[float]],
        article_dense_vecs: list[list[float]],
    ) -> list[SemanticGraphEdge]:
        doc = chunking_result.document
        learned_edges: list[SemanticGraphEdge] = []
        aligned_targets_by_parent: dict[str, set[str]] = defaultdict(set)

        # Bước A: Học liên kết giữa các tầng Cha (Chương/Mục <-> Chương/Mục) của các văn bản khác nhau
        for pt, p_vec in zip(chunking_result.parent_topics, parent_dense_vecs):
            matches = self.qdrant.find_cross_doc_similar_parents(
                dense_vector=p_vec,
                exclude_doc_id=doc.doc_id,
                min_score=self.settings.parent_topic_similarity_threshold,
                limit=3,
            )
            for m in matches:
                target_id = str(m.get("parent_topic_id") or "")
                target_label = str(m.get("node_label") or "")
                if not target_id or target_label not in {"Chapter", "Section"}:
                    continue
                aligned_targets_by_parent[pt.node_id].add(target_id)
                learned_edges.append(
                    SemanticGraphEdge(
                        source_id=pt.node_id,
                        source_label=pt.node_label,
                        target_id=target_id,
                        target_label=target_label,  # type: ignore[arg-type]
                        relation_type="ALIGNED_TOPIC",
                        score=float(m["score"]),
                    )
                )

        # Tập các văn bản có quan hệ hướng dẫn / sửa đổi trực tiếp với văn bản đang nạp
        explicit_related_docs = {
            slugify_identifier(num)
            for num in (doc.guides_documents + doc.amends_documents)
            if num
        }
        try:
            explicit_related_docs.update(self.neo4j.get_related_doc_ids(doc.doc_id))
        except Exception:
            pass
        related_doc_list = sorted(explicit_related_docs)

        # Bước B: Học liên kết cụ thể hóa cấp Điều ([:ELABORATES]) bên trong phạm vi Cha đã khớp hoặc văn bản hướng dẫn
        for art, a_vec in zip(chunking_result.articles, article_dense_vecs):
            candidate_parents: set[str] = set()
            if art.section_id and art.section_id in aligned_targets_by_parent:
                candidate_parents.update(aligned_targets_by_parent[art.section_id])
            if art.chapter_id and art.chapter_id in aligned_targets_by_parent:
                candidate_parents.update(aligned_targets_by_parent[art.chapter_id])

            # Nếu văn bản chia Chương/Mục rõ ràng, chỉ nối Điều khi tầng Cha đã khớp hoặc thuộc cặp văn bản GUIDES/AMENDS
            has_hierarchy = bool(chunking_result.parent_topics)
            if has_hierarchy and not candidate_parents and not related_doc_list:
                continue

            effective_threshold = (
                self.settings.article_elaborates_similarity_threshold
                if (candidate_parents or related_doc_list)
                else max(0.83, self.settings.article_elaborates_similarity_threshold + 0.05)
            )

            art_matches = self.qdrant.find_cross_doc_similar_articles(
                dense_vector=a_vec,
                exclude_doc_id=doc.doc_id,
                candidate_parent_ids=sorted(candidate_parents) if candidate_parents else None,
                candidate_doc_ids=related_doc_list if related_doc_list else None,
                min_score=effective_threshold,
                limit=2,
            )
            for m in art_matches:
                target_art_id = str(m.get("article_id") or "")
                if not target_art_id:
                    continue
                learned_edges.append(
                    SemanticGraphEdge(
                        source_id=art.node_id,
                        source_label="Article",
                        target_id=target_art_id,
                        target_label="Article",
                        relation_type="ELABORATES",
                        score=float(m["score"]),
                    )
                )

        return learned_edges

    def ingest_directory(self, directory_path: str | Path) -> list[IngestResponse]:
        dir_path = Path(directory_path)
        if not dir_path.exists() or not dir_path.is_dir():
            raise FileNotFoundError(f"Thư mục không tồn tại: {dir_path}")

        files = sorted(
            f
            for f in dir_path.rglob("*")
            if f.is_file()
            and f.suffix.lower() in SUPPORTED_EXTENSIONS
            and not f.name.lower().startswith("readme")
        )

        responses: list[IngestResponse] = []
        for file in files:
            resp = self.ingest_file(file)
            responses.append(resp)
        return responses
