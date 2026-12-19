from typing import Literal, Optional
from pydantic import BaseModel, Field


# ==========================================
# 1. Legal Document & Graph Schema Models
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
    order: int


class SectionNode(BaseModel):
    node_id: str
    doc_id: str
    chapter_id: Optional[str] = None
    section_code: str
    title: str
    order: int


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
    articles: list[ArticleNode] = Field(default_factory=list)
    clauses: list[ClauseChunk] = Field(default_factory=list)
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
    articles_count: int
    clauses_count: int
    relations_count: int
    source_file: str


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
    retrieval_source: Literal[
        "direct_match",
        "vector_hybrid",
        "graph_reference",
        "graph_amendment",
    ] = "vector_hybrid"
    referenced_from: list[str] = Field(default_factory=list)
    amended_by: list[str] = Field(default_factory=list)
    guided_by: list[str] = Field(default_factory=list)
    matched_clauses: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Câu hỏi hoặc từ khóa pháp lý cần tra cứu")
    doc_number_filter: Optional[str] = Field(default=None, description="Lọc theo số hiệu văn bản (tùy chọn)")
    only_active: bool = Field(default=False, description="Chỉ lấy văn bản đang còn hiệu lực")
    top_k: int = Field(default=5, ge=1, le=20)
    expand_graph: bool = Field(default=True, description="Mở rộng 1-hop lấy các Điều tham chiếu/sửa đổi từ Neo4j")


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
