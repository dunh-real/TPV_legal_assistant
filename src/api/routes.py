import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from databases.neo4j_client import Neo4jGraphClient, get_neo4j_client
from databases.postgres_client import PostgresMetadataClient, get_postgres_client
from databases.qdrant_client import QdrantVectorClient, get_qdrant_client
from src.core.config import get_settings
from src.core.generator import LegalAnswerGenerator, get_generator
from src.core.multi_source_retriever import MultiSourceRetriever, get_multi_source_retriever
from src.core.retriever import LegalGraphRAGRetriever, get_retriever
from src.models.schemas import (
    ArticleGraphResponse,
    ChatRequest,
    ChatResponse,
    CorporateStyleProfile,
    DocumentReviewResponse,
    DraftFromTemplateRequest,
    DraftFromTemplateResponse,
    EnterpriseChatRequest,
    EnterpriseChatResponse,
    EnterpriseIngestResponse,
    IngestMetadataOverride,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    TemplateRecord,
)
from src.services.document_review_service import DocumentReviewService, get_document_review_service
from src.services.drafting_service import DraftingService, get_drafting_service
from src.services.enterprise_ingestion_service import (
    EnterpriseIngestionService,
    get_enterprise_ingestion_service,
)
from src.services.ingestion_service import SUPPORTED_EXTENSIONS, LegalIngestionService
from src.services.template_service import TemplateService, get_template_service

router = APIRouter()


class LocalPathIngestRequest(BaseModel):
    path: str
    override: Optional[IngestMetadataOverride] = None


class ChatSessionSaveRequest(BaseModel):
    session_id: str
    title: str
    knowledge_scope: str = "auto"
    messages: list[dict] = []


class ChatSessionRenameRequest(BaseModel):
    title: str


def get_ingestion_service() -> LegalIngestionService:
    return LegalIngestionService()


@router.get("/health", tags=["System"])
def health_check(
    qdrant: QdrantVectorClient = Depends(get_qdrant_client),
    neo4j: Neo4jGraphClient = Depends(get_neo4j_client),
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    settings = get_settings()
    qdrant_ok = qdrant.ping()
    neo4j_ok = neo4j.ping()
    postgres_ok = postgres.ping()
    return {
        "status": "ok" if (qdrant_ok and neo4j_ok and postgres_ok) else "degraded",
        "services": {
            "qdrant": {"connected": qdrant_ok, "mode": settings.qdrant_mode, "collection": settings.qdrant_collection},
            "neo4j": {"connected": neo4j_ok, "uri": settings.neo4j_uri},
            "postgres": {"connected": postgres_ok},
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


# ==========================================
# 1. Kho 1: Văn bản Pháp luật (Legal GraphRAG)
# ==========================================


@router.post("/api/v1/ingest/file", response_model=IngestResponse, tags=["Kho 1 - Legal Docs"])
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


@router.post("/api/v1/ingest/path", response_model=list[IngestResponse], tags=["Kho 1 - Legal Docs"])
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


@router.post("/api/v1/search", response_model=SearchResponse, tags=["Kho 1 - Legal Docs"])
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


@router.post("/api/v1/chat", response_model=ChatResponse, tags=["Kho 1 - Legal Docs"])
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


@router.get("/api/v1/graph/article/{node_id:path}", response_model=ArticleGraphResponse, tags=["Kho 1 - Legal Docs"])
def inspect_article_graph(
    node_id: str,
    neo4j: Neo4jGraphClient = Depends(get_neo4j_client),
):
    graph_view = neo4j.get_article_graph(node_id)
    if graph_view is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy Điều luật với node_id='{node_id}' trên Neo4j.")
    return graph_view


@router.get("/api/v1/documents", tags=["Kho 1 - Legal Docs"])
def list_ingested_documents(neo4j: Neo4jGraphClient = Depends(get_neo4j_client)):
    try:
        docs = neo4j.list_documents()
    except Exception:
        docs = []
    return {"documents": docs}


# ==========================================
# 2. Tính năng A: Chatbot Đa nguồn & Kho 2 (Doanh nghiệp)
# ==========================================


@router.post("/api/v1/enterprise/chat", response_model=EnterpriseChatResponse, tags=["Tính năng A - Multi-Source Chat"])
def multi_source_chat(
    req: EnterpriseChatRequest,
    multi_retriever: MultiSourceRetriever = Depends(get_multi_source_retriever),
    generator: LegalAnswerGenerator = Depends(get_generator),
):
    bundle = multi_retriever.retrieve_multi_source(
        question=req.question,
        history=req.history,
        knowledge_scope=req.knowledge_scope,
        doc_number_filter=req.doc_number_filter,
        enterprise_category_filter=req.enterprise_category_filter,
        top_k=req.top_k,
    )
    analyzed = bundle["analyzed"]
    citations = multi_retriever.build_citations(bundle["legal_contexts"], bundle["enterprise_contexts"])

    if req.stream:

        def event_stream():
            meta_payload = {
                "type": "citations",
                "intent": analyzed.intent,
                "knowledge_scope_used": bundle["scope_used"],
                "standalone_query": analyzed.standalone_query,
                "citations": [c.model_dump() for c in citations],
                "suggested_templates": bundle.get("suggested_templates", []),
            }
            yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

            for token in generator.stream_generate_multi_source(
                question=req.question,
                retrieval_bundle=bundle,
                history=req.history,
            ):
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    answer = generator.generate_multi_source(
        question=req.question,
        retrieval_bundle=bundle,
        history=req.history,
    )
    return EnterpriseChatResponse(
        question=req.question,
        intent=analyzed.intent,
        standalone_query=analyzed.standalone_query,
        knowledge_scope_used=bundle["scope_used"],
        answer=answer,
        citations=citations,
        legal_contexts=bundle["legal_contexts"],
    )


@router.post("/api/v1/enterprise/ingest", response_model=EnterpriseIngestResponse, tags=["Kho 2 - Enterprise Docs"])
def ingest_enterprise_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    doc_code: str = Form(default=""),
    category: str = Form(default="Quy chế nội bộ"),
    department: str = Form(default="Toàn công ty"),
    version: str = Form(default="1.0"),
    effective_date: str = Form(default=""),
    supersedes_doc_ids: Optional[str] = Form(default=None, description="ID/Mã văn bản bị thay thế, phân cách dấu phẩy"),
    amends_doc_ids: Optional[str] = Form(default=None, description="ID/Mã văn bản được sửa đổi, phân cách dấu phẩy"),
    ent_service: EnterpriseIngestionService = Depends(get_enterprise_ingestion_service),
):
    filename = file.filename or "enterprise_doc.docx"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Định dạng '{ext}' không hỗ trợ.")

    def _split_csv(val: Optional[str]) -> list[str]:
        return [x.strip() for x in val.split(",") if x.strip()] if val else []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / Path(filename).name
        with open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        res = ent_service.ingest_file(
            tmp_path,
            title=title or Path(filename).stem,
            doc_code=doc_code,
            category=category,
            department=department,
            version=version,
            effective_date=effective_date,
            supersedes_doc_ids=_split_csv(supersedes_doc_ids),
            amends_doc_ids=_split_csv(amends_doc_ids),
        )
        return res.model_copy(update={"source_file": filename})


@router.get("/api/v1/enterprise/documents", tags=["Kho 2 - Enterprise Docs"])
def list_enterprise_documents(
    category: Optional[str] = None,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    return {"documents": [d.model_dump() for d in postgres.list_enterprise_docs(category=category)]}


@router.delete("/api/v1/enterprise/documents/{doc_id}", tags=["Kho 2 - Enterprise Docs"])
def delete_enterprise_document(
    doc_id: str,
    ent_service: EnterpriseIngestionService = Depends(get_enterprise_ingestion_service),
):
    ok = ent_service.delete_document(doc_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy tài liệu doanh nghiệp '{doc_id}'")
    return {"deleted": True, "doc_id": doc_id}


# ==========================================
# 3. Tính năng B: Rà soát Tài liệu Doanh nghiệp (Format + Conflict Audit)
# ==========================================


@router.post("/api/v1/review/analyze", response_model=DocumentReviewResponse, tags=["Tính năng B - Document Review"])
def analyze_enterprise_documents(
    files: list[UploadFile] = File(..., description="Upload 1 hoặc nhiều file văn bản doanh nghiệp"),
    style_profile_id: str = Form(default="corporate_default"),
    check_enterprise_policy: bool = Form(default=True),
    review_service: DocumentReviewService = Depends(get_document_review_service),
):
    if not files:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất 1 file để rà soát.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        saved_files: list[tuple[str, Path]] = []
        for idx, up in enumerate(files, start=1):
            orig_name = up.filename or f"document_{idx}.docx"
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(status_code=400, detail=f"File '{orig_name}' có định dạng '{ext}' không hỗ trợ.")
            dst = Path(tmp_dir) / f"{idx}_{Path(orig_name).name}"
            with open(dst, "wb") as out_f:
                shutil.copyfileobj(up.file, out_f)
            saved_files.append((orig_name, dst))

        return review_service.review_files(
            files=saved_files,
            style_profile_id=style_profile_id,
            check_enterprise_policy=check_enterprise_policy,
        )


@router.get("/api/v1/review/history", tags=["Tính năng B - Document Review"])
def list_review_history(
    limit: int = 20,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    return {"history": postgres.list_review_history(limit=limit)}


@router.get("/api/v1/review/{review_id}", response_model=DocumentReviewResponse, tags=["Tính năng B - Document Review"])
def get_review_detail(
    review_id: str,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    report = postgres.get_review_report(review_id)
    if not report:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy báo cáo review_id='{review_id}'")
    return report


@router.get("/api/v1/style-profiles", tags=["Tính năng B - Document Review"])
def list_style_profiles(postgres: PostgresMetadataClient = Depends(get_postgres_client)):
    return {"profiles": [p.model_dump() for p in postgres.list_style_profiles()]}


@router.post("/api/v1/style-profiles", response_model=CorporateStyleProfile, tags=["Tính năng B - Document Review"])
def save_style_profile(
    profile: CorporateStyleProfile,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    postgres.upsert_style_profile(profile)
    return profile


# ==========================================
# 4. Tính năng C: Kho Template & AI Soạn thảo Văn bản
# ==========================================


@router.post("/api/v1/templates/upload", response_model=TemplateRecord, tags=["Tính năng C - Templates & Drafting"])
def upload_template(
    file: UploadFile = File(...),
    name: str = Form(...),
    category: str = Form(default="Hợp đồng"),
    description: str = Form(default=""),
    tpl_service: TemplateService = Depends(get_template_service),
):
    filename = file.filename or "template.docx"
    ext = Path(filename).suffix.lower()
    if ext not in {".docx", ".md", ".txt"}:
        raise HTTPException(status_code=400, detail="Template chỉ hỗ trợ .docx, .md hoặc .txt")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / Path(filename).name
        with open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        return tpl_service.upload_template(
            file_path=tmp_path,
            name=name,
            category=category,
            description=description,
        )


@router.get("/api/v1/templates", tags=["Tính năng C - Templates & Drafting"])
def list_templates(
    category: Optional[str] = None,
    tpl_service: TemplateService = Depends(get_template_service),
):
    return {"templates": [t.model_dump() for t in tpl_service.list_templates(category=category)]}


@router.delete("/api/v1/templates/{template_id}", tags=["Tính năng C - Templates & Drafting"])
def delete_template(
    template_id: str,
    tpl_service: TemplateService = Depends(get_template_service),
):
    if not tpl_service.delete_template(template_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy template '{template_id}'")
    return {"deleted": True, "template_id": template_id}


@router.post("/api/v1/draft", response_model=DraftFromTemplateResponse, tags=["Tính năng C - Templates & Drafting"])
def draft_from_template(
    req: DraftFromTemplateRequest,
    drafting_service: DraftingService = Depends(get_drafting_service),
):
    try:
        return drafting_service.draft_document(
            user_prompt=req.user_prompt,
            template_id=req.template_id,
            explicit_variables=req.variables,
            run_compliance_check=req.run_compliance_check,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/api/v1/draft/download/{draft_id}", tags=["Tính năng C - Templates & Drafting"])
def download_draft_docx(
    draft_id: str,
    drafting_service: DraftingService = Depends(get_drafting_service),
):
    file_path = drafting_service.get_draft_file_path(draft_id)
    if not file_path:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy file dự thảo '{draft_id}'")
    return FileResponse(
        path=str(file_path),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"{draft_id}.docx",
    )


# ==========================================
# 5. Quản lý Lịch sử Đoạn chat (PostgreSQL)
# ==========================================


@router.get("/api/v1/chat/sessions", tags=["Chat Sessions"])
def list_chat_sessions(
    limit: int = 30,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    return {"sessions": postgres.list_chat_sessions(limit=limit)}


@router.get("/api/v1/chat/sessions/{session_id}", tags=["Chat Sessions"])
def get_chat_session(
    session_id: str,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    sess = postgres.get_chat_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đoạn chat '{session_id}'")
    return sess


@router.post("/api/v1/chat/sessions", tags=["Chat Sessions"])
def save_chat_session(
    req: ChatSessionSaveRequest,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    return postgres.upsert_chat_session(
        session_id=req.session_id,
        title=req.title,
        knowledge_scope=req.knowledge_scope,
        messages=req.messages,
    )


@router.patch("/api/v1/chat/sessions/{session_id}", tags=["Chat Sessions"])
def rename_chat_session(
    session_id: str,
    req: ChatSessionRenameRequest,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    if not postgres.rename_chat_session(session_id, req.title):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đoạn chat '{session_id}'")
    return {"renamed": True, "session_id": session_id, "title": req.title}


@router.delete("/api/v1/chat/sessions/{session_id}", tags=["Chat Sessions"])
def delete_chat_session(
    session_id: str,
    postgres: PostgresMetadataClient = Depends(get_postgres_client),
):
    if not postgres.delete_chat_session(session_id):
        raise HTTPException(status_code=404, detail=f"Không tìm thấy đoạn chat '{session_id}'")
    return {"deleted": True, "session_id": session_id}
