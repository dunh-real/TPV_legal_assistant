from typing import Literal, Optional
from pydantic import BaseModel, Field


# ==========================================
# 1. Legal Document & Multi-Layer Graph Models
# ==========================================


class LegalDocumentMetadata(BaseModel):
    doc_id: str = Field(..., description="Mã định danh chuẩn hóa của văn bản, VD: 45_2019_QH14")
    title: str = Field(..., description="Tên văn bản pháp luật, VD: BỘ LUẬT LAO ĐỘNG")
    number: str = Field(..., description="Số hiệu văn bản, VD: 45/2019/QH14")
    doc_type: str = Field(default="Văn bản pháp luật", description="Loại văn bản: Bộ luật, Luật, Nghị định, Thông tư...")
    promulgation_date: str = Field(default="", description="Ngày ban hành")
    effective_date: str = Field(default="", description="Ngày có hiệu lực")
    expiration_date: str = Field(default="Đang có hiệu lực", description="Tình trạng / Ngày hết hiệu lực")
    update_date: str = Field(default="", description="Ngày cập nhật")
    amends_documents: list[str] = Field(default_factory=list, description="Danh sách số hiệu văn bản được sửa đổi, bổ sung")
    guides_documents: list[str] = Field(default_factory=list, description="Danh sách số hiệu văn bản được hướng dẫn chi tiết")
    replaces_documents: list[str] = Field(default_factory=list, description="Danh sách số hiệu văn bản bị thay thế/bãi bỏ")


class ChapterNode(BaseModel):
    node_id: str
    doc_id: str
    chapter_code: str
    title: str
    summary_text: str = ""
    order: int


class SectionNode(BaseModel):
    node_id: str
    doc_id: str
    chapter_id: Optional[str] = None
    section_code: str
    title: str
    summary_text: str = ""
    order: int


class ParentTopicUnit(BaseModel):
    """Đơn vị ngữ nghĩa tầng Cha (Chương hoặc Mục) được tạo Vector riêng để phục vụ Top-Down Search & Học liên kết liên văn bản."""

    node_id: str
    qdrant_point_id: str
    node_label: Literal["Chapter", "Section"]
    doc_id: str
    doc_number: str
    doc_title: str
    title: str
    summary_text: str
    embedding_text: str
    child_article_ids: list[str] = Field(default_factory=list)
    status: str = "Đang có hiệu lực"


class ArticleNode(BaseModel):
    node_id: str = Field(..., description="VD: 45_2019_QH14:Dieu_36")
    doc_id: str
    doc_number: str
    doc_title: str
    chapter_id: Optional[str] = None
    chapter_title: str = ""
    section_id: Optional[str] = None
    section_title: str = ""
    article_num: str = Field(..., description="Số điều, VD: 36, 107a")
    heading: str = Field(..., description="Tiêu đề đầy đủ của Điều")
    full_text: str = Field(..., description="Toàn văn nội dung Điều luật")
    word_count: int = 0
    is_oversized: bool = Field(
        default=False,
        description="True nếu Điều quá dài (VD: Giải thích từ ngữ > 1200 từ), ưu tiên dùng Khoản khớp thay vì toàn Điều",
    )
    status: str = "Đang có hiệu lực"
    order: int = 0


class ClauseChunk(BaseModel):
    node_id: str = Field(..., description="ID dễ đọc trên Neo4j, VD: 45_2019_QH14:Dieu_36:Khoan_1:Diem_d")
    qdrant_point_id: str = Field(..., description="UUID5 cố định sinh từ node_id để lưu vào Qdrant")
    article_id: str = Field(..., description="Tham chiếu tới ArticleNode.node_id")
    parent_topic_id: str = Field(default="", description="ID của Mục hoặc Chương cha trực tiếp")
    doc_id: str
    doc_number: str
    doc_title: str
    chapter_title: str = ""
    section_title: str = ""
    article_heading: str
    clause_label: str = Field(..., description="Nhãn định vị, VD: Khoản 1, Khoản 1 Điểm đ")
    raw_text: str = Field(..., description="Nội dung Khoản/Điểm đã kế thừa câu dẫn")
    embedding_text: str = Field(..., description="Nội dung kèm Contextual Header phân cấp để đưa vào Embedding")
    status: str = "Đang có hiệu lực"
    order: int = 0


class LegalConceptNode(BaseModel):
    """Node Khái niệm Pháp lý chuẩn trích xuất từ các Điều 'Giải thích từ ngữ'."""

    concept_id: str = Field(..., description="VD: CONCEPT:NGUOI_LAO_DONG")
    term: str = Field(..., description="Thuật ngữ được định nghĩa, VD: Người lao động")
    definition: str = Field(..., description="Nội dung giải thích pháp lý của thuật ngữ")
    defined_in_article_id: str
    doc_id: str
    doc_number: str
    doc_title: str


class ConceptRelation(BaseModel):
    article_id: str
    concept_id: str
    relation_type: Literal["DEFINES_CONCEPT", "USES_CONCEPT"]


class SequentialArticleEdge(BaseModel):
    """Cạnh thứ tự lập pháp (:Article)-[:NEXT_ARTICLE]->(:Article) giữa các Điều liền kề cùng Mục/Chương."""

    from_article_id: str
    to_article_id: str
    parent_scope_id: str


class SemanticGraphEdge(BaseModel):
    """Cạnh liên kết ngữ nghĩa tự học lúc Ingest giữa các tầng Cha (ALIGNED_TOPIC) và tầng Điều (ELABORATES) liên văn bản."""

    source_id: str
    source_label: Literal["Chapter", "Section", "Article"]
    target_id: str
    target_label: Literal["Chapter", "Section", "Article"]
    relation_type: Literal["ALIGNED_TOPIC", "ELABORATES"]
    score: float


class GraphRelation(BaseModel):
    source_id: str
    source_label: Literal["LegalDocument", "Article", "Clause"]
    target_id: str
    target_label: Literal["LegalDocument", "Article"]
    relation_type: Literal["REFERENCES", "AMENDS", "GUIDES", "REPLACES"]
    raw_mention: str = ""


class ChunkingResult(BaseModel):
    document: LegalDocumentMetadata
    chapters: list[ChapterNode] = Field(default_factory=list)
    sections: list[SectionNode] = Field(default_factory=list)
    parent_topics: list[ParentTopicUnit] = Field(default_factory=list)
    articles: list[ArticleNode] = Field(default_factory=list)
    clauses: list[ClauseChunk] = Field(default_factory=list)
    concepts: list[LegalConceptNode] = Field(default_factory=list)
    concept_relations: list[ConceptRelation] = Field(default_factory=list)
    next_article_edges: list[SequentialArticleEdge] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)


# ==========================================
# 2. Ingestion, Retrieval & Chat API Models
# ==========================================


class IngestMetadataOverride(BaseModel):
    title: Optional[str] = None
    number: Optional[str] = None
    doc_type: Optional[str] = None
    promulgation_date: Optional[str] = None
    effective_date: Optional[str] = None
    expiration_date: Optional[str] = None
    amends_documents: list[str] = Field(default_factory=list)
    guides_documents: list[str] = Field(default_factory=list)
    replaces_documents: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    doc_id: str
    title: str
    number: str
    chapters_count: int
    sections_count: int
    parent_topics_count: int = 0
    articles_count: int
    clauses_count: int
    concepts_count: int = 0
    relations_count: int
    learned_semantic_edges_count: int = 0
    source_file: str


RetrievalSourceType = Literal[
    "direct_match",
    "vector_hybrid",
    "parent_top_down",
    "sibling_adjacent",
    "graph_reference",
    "graph_amendment",
    "semantic_elaboration",
]


class RetrievedArticleContext(BaseModel):
    article_id: str
    doc_id: str = ""
    doc_title: str
    doc_number: str
    chapter_title: str = ""
    section_title: str = ""
    article_heading: str
    content: str
    status: str = "Đang có hiệu lực"
    score: float = 0.0
    retrieval_source: RetrievalSourceType = "vector_hybrid"
    referenced_from: list[str] = Field(default_factory=list)
    amended_by: list[str] = Field(default_factory=list)
    guided_by: list[str] = Field(default_factory=list)
    defined_concepts: list[str] = Field(
        default_factory=list,
        description="Định nghĩa thuật ngữ pháp lý liên quan kéo 1-hop từ (:LegalConcept) trên Neo4j",
    )
    matched_clauses: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Câu hỏi hoặc từ khóa pháp lý cần tra cứu")
    doc_number_filter: Optional[str] = Field(default=None, description="Lọc theo số hiệu văn bản (tùy chọn)")
    only_active: bool = Field(default=False, description="Chỉ lấy văn bản đang còn hiệu lực")
    top_k: int = Field(default=5, ge=1, le=20)
    expand_graph: bool = Field(default=True, description="Mở rộng đồ thị đa tầng Neo4j (Cha/Anh em/Khái niệm/Liên văn bản)")


class SearchResponse(BaseModel):
    query: str
    detected_articles: list[str] = Field(default_factory=list)
    detected_doc_numbers: list[str] = Field(default_factory=list)
    results: list[RetrievedArticleContext]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Câu hỏi tư vấn pháp lý")
    history: list[ChatMessage] = Field(default_factory=list, description="Lịch sử hội thoại trước đó")
    doc_number_filter: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=12)
    stream: bool = Field(default=False, description="Trả kết quả dạng SSE Streaming hay JSON")


class LegalCitation(BaseModel):
    article_id: str
    doc_title: str
    doc_number: str
    article_heading: str
    status: str
    retrieval_source: str
    referenced_from: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    question: str
    standalone_query: str
    answer: str
    citations: list[LegalCitation]
    contexts: list[RetrievedArticleContext]


class GraphNeighbor(BaseModel):
    node_id: str
    label: str
    heading: str = ""
    doc_number: str = ""
    relation_type: str
    direction: Literal["OUTGOING", "INCOMING"]


class ArticleGraphResponse(BaseModel):
    article: ArticleNode
    outgoing_relations: list[GraphNeighbor] = Field(default_factory=list)
    incoming_relations: list[GraphNeighbor] = Field(default_factory=list)


# ==========================================
# 3. Enterprise Documents, Audit & Template Models
# ==========================================


class EnterpriseDocMetadata(BaseModel):
    doc_id: str
    title: str
    doc_code: str = ""
    category: str = "Quy chế nội bộ"
    department: str = "Toàn công ty"
    version: str = "1.0"
    effective_date: str = ""
    status: str = "Đang có hiệu lực"
    supersedes_doc_ids: list[str] = Field(default_factory=list)
    amends_doc_ids: list[str] = Field(default_factory=list)
    file_path: str = ""
    sections_count: int = 0
    clauses_count: int = 0
    created_at: str = ""


class EnterpriseSectionNode(BaseModel):
    node_id: str
    doc_id: str
    title: str
    summary_text: str = ""
    full_text: str = ""
    order: int = 0


class EnterpriseClauseChunk(BaseModel):
    node_id: str
    qdrant_point_id: str
    section_id: str
    doc_id: str
    doc_title: str
    doc_code: str = ""
    category: str = "Quy chế nội bộ"
    department: str = "Toàn công ty"
    section_title: str
    raw_text: str
    embedding_text: str
    status: str = "Đang có hiệu lực"
    order: int = 0


class EnterpriseIngestResponse(BaseModel):
    doc_id: str
    title: str
    doc_code: str
    category: str
    department: str
    version: str
    status: str
    sections_count: int
    clauses_count: int
    superseded_docs: list[str] = Field(default_factory=list)
    source_file: str


class CorporateStyleProfile(BaseModel):
    profile_id: str = "corporate_default"
    name: str = "Chuẩn Văn bản Doanh nghiệp (Mặc định)"
    allowed_fonts: list[str] = Field(default_factory=lambda: ["Times New Roman", "Arial", "Calibri"])
    primary_font: str = "Times New Roman"
    body_font_size_pt: float = 13.0
    size_tolerance_pt: float = 1.5
    min_line_spacing: float = 1.0
    max_line_spacing: float = 1.6
    require_national_header: bool = False
    require_company_header_or_party_info: bool = True
    require_signature_block: bool = True


class FormatIssue(BaseModel):
    rule_code: str
    category: Literal["structure", "consistency", "page", "administrative", "skipped"] = "structure"
    severity: Literal["HIGH", "MEDIUM", "LOW", "warning", "info", "skipped"] = "warning"
    location: str
    message: str
    suggestion: str = ""


class FormatAuditReport(BaseModel):
    score: int = Field(..., ge=0, le=100)
    profile_used: str
    has_format_info: bool = True
    total_paragraphs: int = 0
    total_tables: int = 0
    detected_fonts: list[str] = Field(default_factory=list)
    skipped_groups: list[dict[str, str]] = Field(default_factory=list)
    issues: list[FormatIssue] = Field(default_factory=list)


class MechanicalFinding(BaseModel):
    rule_code: str
    type: Literal["spacing", "punctuation", "duplicate", "placeholder"]
    severity: Literal["warning", "info"] = "warning"
    start: int
    end: int
    excerpt: str
    suggest: str = ""
    message: str


class TextReviewFinding(BaseModel):
    type: Literal["spelling", "grammar", "wording", "logic", "missing"]
    severity: Literal["warning", "info"] = "warning"
    source: Literal["spell_llm", "review_llm"] = "review_llm"
    quote: str
    suggest: str = ""
    reason: str = ""
    start: int = -1
    end: int = -1


class ConflictFinding(BaseModel):
    clause_id: str = ""
    clause_excerpt: str
    severity: Literal["CONFLICT", "WARNING", "MISSING", "COMPLIANT"]
    source_scope: Literal["LAW", "ENTERPRISE_POLICY", "CROSS_DOCUMENT"] = "LAW"
    legal_basis: str = ""
    explanation: str
    suggested_revision: str = ""


class SingleFileReviewResult(BaseModel):
    filename: str
    doc_type_guess: str = "Văn bản doanh nghiệp"
    executive_summary: str
    key_entities: list[str] = Field(default_factory=list)
    document_text: str = ""
    format_report: FormatAuditReport
    mechanical_findings: list[MechanicalFinding] = Field(default_factory=list)
    spelling_findings: list[TextReviewFinding] = Field(default_factory=list)
    text_review_findings: list[TextReviewFinding] = Field(default_factory=list)
    conflict_findings: list[ConflictFinding] = Field(default_factory=list)


class DocumentReviewResponse(BaseModel):
    review_id: str
    created_at: str
    files_count: int
    file_results: list[SingleFileReviewResult]
    cross_document_findings: list[ConflictFinding] = Field(default_factory=list)
    overall_risk_level: Literal["HIGH", "MEDIUM", "LOW"] = "LOW"


class TemplateVariable(BaseModel):
    key: str
    label: str
    var_type: Literal["text", "date", "number", "currency", "multiline"] = "text"
    required: bool = True
    default_value: str = ""
    example: str = ""


class TemplateRecord(BaseModel):
    template_id: str
    name: str
    category: str = "Hợp đồng"
    description: str = ""
    file_ext: str = ".docx"
    file_path: str = ""
    variables_schema: list[TemplateVariable] = Field(default_factory=list)
    created_at: str = ""


class DraftFromTemplateRequest(BaseModel):
    template_id: Optional[str] = None
    user_prompt: str = Field(..., min_length=3)
    variables: dict[str, str] = Field(default_factory=dict)
    run_compliance_check: bool = True


class DraftFromTemplateResponse(BaseModel):
    draft_id: str
    template_id: str
    template_name: str
    status: Literal["READY", "NEEDS_MORE_INFO"]
    extracted_variables: dict[str, str]
    missing_required_variables: list[TemplateVariable] = Field(default_factory=list)
    compliance_warnings: list[str] = Field(default_factory=list)
    preview_text: str = ""
    download_url: str = ""


class MultiSourceCitation(BaseModel):
    source_type: Literal["LAW", "ENTERPRISE"]
    source_id: str
    title: str
    code_or_number: str
    heading: str
    status: str
    retrieval_source: str = ""
    excerpt: str = ""


class EnterpriseChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    knowledge_scope: Literal["auto", "legal", "enterprise", "general"] = "auto"
    doc_number_filter: Optional[str] = None
    enterprise_category_filter: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=12)
    stream: bool = False


class EnterpriseChatResponse(BaseModel):
    question: str
    intent: str
    standalone_query: str
    knowledge_scope_used: str
    answer: str
    citations: list[MultiSourceCitation] = Field(default_factory=list)
    legal_contexts: list[RetrievedArticleContext] = Field(default_factory=list)
