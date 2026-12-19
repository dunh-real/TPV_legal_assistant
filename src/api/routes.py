import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.core.generator import LegalAnswerGenerator, get_generator
from src.core.retriever import LegalGraphRAGRetriever, get_retriever
from src.models.schemas import (
    ArticleGraphResponse,
    ChatRequest,
    ChatResponse,
    IngestMetadataOverride,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from src.services.ingestion_service import SUPPORTED_EXTENSIONS, LegalIngestionService

router = APIRouter()


class LocalPathIngestRequest(BaseModel):
    path: str
    override: Optional[IngestMetadataOverride] = None


def get_ingestion_service() -> LegalIngestionService:
    return LegalIngestionService()


@router.get("/health", tags=["System"])
def health_check(
    qdrant: QdrantVectorClient = Depends(get_qdrant_client),
    neo4j: Neo4jGraphClient = Depends(get_neo4j_client),
):
    settings = get_settings()
    qdrant_ok = qdrant.ping()
    neo4j_ok = neo4j.ping()
    return {
        "status": "ok" if (qdrant_ok and neo4j_ok) else "degraded",
        "services": {
            "qdrant": {"connected": qdrant_ok, "mode": settings.qdrant_mode, "collection": settings.qdrant_collection},
            "neo4j": {"connected": neo4j_ok, "uri": settings.neo4j_uri},
            "llm": {
                "provider": settings.llm_provider,
                "model": settings.ollama_model
                if settings.llm_provider == "ollama"
                else settings.openai_model,
            },
            "embeddings": {
                "dense": settings.dense_model_name,
                "sparse": settings.sparse_model_name,
                "reranker": settings.reranker_model_name if settings.enable_reranker else "disabled",
            },
        },
    }


@router.post("/api/v1/ingest/file", response_model=IngestResponse, tags=["Self-Ingestion"])
def ingest_uploaded_file(
    file: UploadFile = File(..., description="File văn bản luật (.txt, .md, .docx, .pdf)"),
    title: Optional[str] = Form(default=None),
    number: Optional[str] = Form(default=None),
    doc_type: Optional[str] = Form(default=None),
    promulgation_date: Optional[str] = Form(default=None),
    effective_date: Optional[str] = Form(default=None),
    expiration_date: Optional[str] = Form(default=None),
    amends_documents: Optional[str] = Form(default=None, description="Phân cách bằng dấu phẩy, VD: 45/2019/QH14"),
    guides_documents: Optional[str] = Form(default=None, description="Phân cách bằng dấu phẩy"),
    replaces_documents: Optional[str] = Form(default=None, description="Phân cách bằng dấu phẩy"),
    ingestion_service: LegalIngestionService = Depends(get_ingestion_service),
):
    filename = file.filename or "uploaded_document.txt"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext}' không hỗ trợ. Chỉ chấp nhận: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    def _split_csv(val: Optional[str]) -> list[str]:
        return [x.strip() for x in val.split(",") if x.strip()] if val else []

    override = IngestMetadataOverride(
        title=title,
        number=number,
        doc_type=doc_type,
        promulgation_date=promulgation_date,
        effective_date=effective_date,
        expiration_date=expiration_date,
        amends_documents=_split_csv(amends_documents),
        guides_documents=_split_csv(guides_documents),
        replaces_documents=_split_csv(replaces_documents),
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / Path(filename).name
        with open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)

        result = ingestion_service.ingest_file(tmp_path, override=override)
        return result.model_copy(update={"source_file": filename})


@router.post("/api/v1/ingest/path", response_model=list[IngestResponse], tags=["Self-Ingestion"])
def ingest_local_path(
    req: LocalPathIngestRequest,
    ingestion_service: LegalIngestionService = Depends(get_ingestion_service),
):
    target = Path(req.path)
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đường dẫn: {target}")

    if target.is_dir():
        return ingestion_service.ingest_directory(target)
    return [ingestion_service.ingest_file(target, override=req.override)]


@router.post("/api/v1/search", response_model=SearchResponse, tags=["Search & Consultation"])
def search_legal_articles(
    req: SearchRequest,
    retriever: LegalGraphRAGRetriever = Depends(get_retriever),
):
    return retriever.search(
        query=req.query,
        doc_number_filter=req.doc_number_filter,
        only_active=req.only_active,
        top_k=req.top_k,
        expand_graph=req.expand_graph,
    )


@router.post("/api/v1/chat", response_model=ChatResponse, tags=["Search & Consultation"])
def chat_legal_consultation(
    req: ChatRequest,
    retriever: LegalGraphRAGRetriever = Depends(get_retriever),
    generator: LegalAnswerGenerator = Depends(get_generator),
):
    analyzed, contexts = retriever.retrieve(
        query=req.question,
        history=req.history,
        doc_number_filter=req.doc_number_filter,
        top_k=req.top_k,
        expand_graph=True,
        use_router=True,
    )
    citations = generator.extract_citations(contexts) if analyzed.needs_retrieval else []

    if req.stream:

        def event_stream():
            meta_payload = {
                "type": "citations",
                "intent": analyzed.intent,
                "standalone_query": analyzed.standalone_query,
                "citations": [c.model_dump() for c in citations],
            }
            yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

            for token in generator.stream_generate(
                question=req.question,
                contexts=contexts,
                history=req.history,
                analyzed=analyzed,
            ):
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = generator.generate(
        question=req.question,
        contexts=contexts,
        history=req.history,
        analyzed=analyzed,
    )
    return ChatResponse(
        question=req.question,
        standalone_query=analyzed.standalone_query,
        answer=answer,
        citations=citations,
        contexts=contexts,
    )


@router.get("/api/v1/graph/article/{node_id:path}", response_model=ArticleGraphResponse, tags=["Legal Graph"])
def inspect_article_graph(
    node_id: str,
    neo4j: Neo4jGraphClient = Depends(get_neo4j_client),
):
    graph_view = neo4j.get_article_graph(node_id)
    if graph_view is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Điều luật với node_id='{node_id}' trên Neo4j.")
    return graph_view
