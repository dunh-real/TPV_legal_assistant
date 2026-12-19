from pathlib import Path
from typing import Optional

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.models.schemas import IngestMetadataOverride, IngestResponse
from src.services.chunking_service import ChunkingService
from src.services.embedding_service import HybridEmbeddingService, get_embedding_service

SUPPORTED_EXTENSIONS = {".txt", ".md", ".docx", ".pdf"}


class LegalIngestionService:
    """
    Pipeline tự nạp dữ liệu (Self-Ingestion) khép kín:
    File (.txt / .md / .docx / .pdf) -> Chuẩn hóa Markdown -> Chunking Cấu trúc & Bóc tách Graph
    -> Tạo Hybrid Vector (Dense + Sparse BM25) -> Upsert vào Neo4j & Qdrant.
    """

    def __init__(
        self,
        chunker: Optional[ChunkingService] = None,
        embedder: Optional[HybridEmbeddingService] = None,
        neo4j_client: Optional[Neo4jGraphClient] = None,
        qdrant_client: Optional[QdrantVectorClient] = None,
    ):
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

        # 1. Ghi toàn bộ cấu trúc phân cấp & đồ thị quan hệ pháp lý vào Neo4j
        self.neo4j.upsert_chunking_result(chunking_result)

        # 2. Tạo vector Dense + Sparse cho các Khoản/Điểm (đã tiêm Contextual Header) và lưu Qdrant
        embedding_texts = [clause.embedding_text for clause in chunking_result.clauses]
        dense_vecs, sparse_vecs = self.embedder.encode_documents(embedding_texts, batch_size=batch_size)
        self.qdrant.upsert_clauses(
            clauses=chunking_result.clauses,
            dense_vectors=dense_vecs,
            sparse_vectors=sparse_vecs,
        )

        doc = chunking_result.document
        return IngestResponse(
            doc_id=doc.doc_id,
            title=doc.title,
            number=doc.number,
            chapters_count=len(chunking_result.chapters),
            sections_count=len(chunking_result.sections),
            articles_count=len(chunking_result.articles),
            clauses_count=len(chunking_result.clauses),
            relations_count=len(chunking_result.relations),
            source_file=str(path),
        )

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
