from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from main import create_app
from src.api.routes import get_ingestion_service
from src.core.generator import get_generator
from src.core.query_processor import LegalQueryProcessor
from src.core.retriever import get_retriever
from src.models.schemas import (
    ChatMessage,
    IngestResponse,
    LegalCitation,
    RetrievedArticleContext,
    SearchResponse,
)
from src.services.chunking_service import ChunkingService
from src.services.embedding_service import VietnameseBM25SparseEmbedding


SAMPLE_LAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "bo_luat_lao_dong_mau.txt"


def test_rewrite_and_structure_chunking_on_sample_law():
    # Đặt max_clause_chars=500 để kiểm chứng tách Điểm kèm Kế thừa câu dẫn (Lead-in Inheritance) ở Khoản 1 Điều 36
    chunker = ChunkingService(max_clause_chars=500)
    result = chunker.process_file(SAMPLE_LAW_PATH)

    # 1. Kiểm tra trích xuất Metadata văn bản
    assert result.document.doc_id == "45_2019_QH14"
    assert result.document.number == "45/2019/QH14"
    assert "BỘ LUẬT LAO ĐỘNG" in result.document.title.upper()
    assert result.document.promulgation_date == "20/11/2019"
    assert result.document.effective_date == "01/01/2021"
    assert "10/2012/QH13" in result.document.replaces_documents

    # 2. Kiểm tra phân cấp Chương -> Mục -> Điều
    assert len(result.chapters) == 3
    assert len(result.sections) == 1
    article_ids = {a.node_id for a in result.articles}
    assert "45_2019_QH14:Dieu_35" in article_ids
    assert "45_2019_QH14:Dieu_36" in article_ids
    assert "45_2019_QH14:Dieu_39" in article_ids
    assert "45_2019_QH14:Dieu_40" in article_ids

    # 3. Kiểm tra Kế thừa câu dẫn (Lead-in Inheritance) tại Điểm đ Khoản 1 Điều 36
    dieu_36_clauses = [c for c in result.clauses if c.article_id == "45_2019_QH14:Dieu_36"]
    diem_dd_chunks = [c for c in dieu_36_clauses if "tự ý bỏ việc" in c.raw_text]
    assert len(diem_dd_chunks) == 1
    diem_dd = diem_dd_chunks[0]
    assert "Người sử dụng lao động có quyền đơn phương chấm dứt hợp đồng lao động" in diem_dd.raw_text
    assert "05 ngày làm việc liên tục" in diem_dd.raw_text

    # 4. Kiểm tra Contextual Header Injection trong embedding_text
    assert "[BỘ LUẬT LAO ĐỘNG (45/2019/QH14)" in diem_dd.embedding_text
    assert "Chương III" in diem_dd.embedding_text
    assert "Mục 3" in diem_dd.embedding_text
    assert "Điều 36" in diem_dd.embedding_text

    # 5. Kiểm tra Deterministic ID (chạy lần 2 phải sinh y hệt UUID5 & node_id)
    result_second = chunker.process_file(SAMPLE_LAW_PATH)
    assert [c.qdrant_point_id for c in result.clauses] == [c.qdrant_point_id for c in result_second.clauses]

    # 6. Kiểm tra trích xuất Cạnh Graph (Neo4j Relations)
    rel_triples = {(r.source_id, r.target_id, r.relation_type) for r in result.relations}
    # Điều 39 tham chiếu các điều 35, 36, 37, 38
    assert ("45_2019_QH14:Dieu_39", "45_2019_QH14:Dieu_35", "REFERENCES") in rel_triples
    assert ("45_2019_QH14:Dieu_39", "45_2019_QH14:Dieu_36", "REFERENCES") in rel_triples
    assert ("45_2019_QH14:Dieu_39", "45_2019_QH14:Dieu_37", "REFERENCES") in rel_triples
    assert ("45_2019_QH14:Dieu_39", "45_2019_QH14:Dieu_38", "REFERENCES") in rel_triples
    # Điều 40 tham chiếu Điều 46
    assert ("45_2019_QH14:Dieu_40", "45_2019_QH14:Dieu_46", "REFERENCES") in rel_triples
    # Điều 35 tham chiếu sang Nghị định 145/2020/NĐ-CP
    assert ("45_2019_QH14:Dieu_35", "145_2020_ND_CP", "REFERENCES") in rel_triples
    # Bộ luật 45/2019/QH14 thay thế Bộ luật 10/2012/QH13
    assert ("45_2019_QH14", "10_2012_QH13", "REPLACES") in rel_triples

    # 7. Kiểm tra 3 Trụ cột Đồ thị Đa tầng mới trong ChunkingService:
    # - Trụ cột 1: ParentTopicUnit (Hồ sơ ngữ nghĩa tầng Mục & Chương)
    parent_ids = {pt.node_id for pt in result.parent_topics}
    assert "45_2019_QH14:CHUONG_III:MUC_3" in parent_ids
    assert "45_2019_QH14:CHUONG_III" in parent_ids
    muc_3_topic = next(pt for pt in result.parent_topics if pt.node_id == "45_2019_QH14:CHUONG_III:MUC_3")
    assert "45_2019_QH14:Dieu_36" in muc_3_topic.child_article_ids
    assert "Điều 36" in muc_3_topic.summary_text

    # - Trụ cột 2: Chuỗi thứ tự lập pháp [:NEXT_ARTICLE] (nối trong cùng Mục/Chương, không nối vọt qua ranh giới Chương)
    next_pairs = {(e.from_article_id, e.to_article_id) for e in result.next_article_edges}
    assert ("45_2019_QH14:Dieu_1", "45_2019_QH14:Dieu_3") in next_pairs
    assert ("45_2019_QH14:Dieu_35", "45_2019_QH14:Dieu_36") in next_pairs
    assert ("45_2019_QH14:Dieu_36", "45_2019_QH14:Dieu_39") in next_pairs
    assert ("45_2019_QH14:Dieu_39", "45_2019_QH14:Dieu_40") in next_pairs
    assert ("45_2019_QH14:Dieu_3", "45_2019_QH14:Dieu_35") not in next_pairs

    # - Trụ cột 4: Bóc tách Node Khái niệm chuẩn (:LegalConcept) từ Điều 3 "Giải thích từ ngữ"
    concept_ids = {c.concept_id for c in result.concepts}
    assert "CONCEPT:NGUOI_LAO_DONG" in concept_ids
    assert "CONCEPT:NGUOI_SU_DUNG_LAO_DONG" in concept_ids
    concept_rels = {(r.article_id, r.concept_id, r.relation_type) for r in result.concept_relations}
    assert ("45_2019_QH14:Dieu_3", "CONCEPT:NGUOI_LAO_DONG", "DEFINES_CONCEPT") in concept_rels
    assert ("45_2019_QH14:Dieu_36", "CONCEPT:NGUOI_LAO_DONG", "USES_CONCEPT") in concept_rels


def test_query_processor_and_sparse_bm25():
    # 1. Kiểm tra chế độ fallback (không dùng LLM Router):
    # - Câu nối tiếp có đại từ tham chiếu pháp lý ("Trường hợp đó") -> ghép ngữ cảnh
    qp_fallback = LegalQueryProcessor(enable_llm_router=False)
    analyzed = qp_fallback.analyze(
        question="Trường hợp đó công ty phải bồi thường mấy tháng lương?",
        history=[
            ChatMessage(
                role="user",
                content="Công ty đơn phương đuổi việc trái Điều 36 và Điều 40 Bộ luật 45/2019/QH14",
            )
        ],
    )
    assert "36" in analyzed.detected_articles
    assert "40" in analyzed.detected_articles
    assert "45/2019/QH14" in analyzed.detected_doc_numbers
    assert analyzed.effective_doc_filter == "45/2019/QH14"

    # - Câu ngắn xã giao ("hi") trong chế độ fallback TUYỆT ĐỐI KHÔNG bị nối bừa vào câu hỏi luật trước đó
    analyzed_hi_fallback = qp_fallback.analyze(
        question="hi",
        history=[ChatMessage(role="user", content="Sa thải trái luật theo Điều 39 xử lý sao?")],
    )
    assert analyzed_hi_fallback.standalone_query == "hi"
    assert analyzed_hi_fallback.detected_articles == []

    # 2. Kiểm tra LLM Semantic Query Router (kể cả khi reasoning model sinh "Here's a thinking process... </think>")
    def fake_reasoning_router_llm(messages):
        user_msg = messages[-1]["content"]
        if "\nhi" in user_msg.lower():
            return (
                "Here's a thinking process:\nUser just greeted me after a legal chat.\n</think>\n"
                '{"intent": "chitchat", "standalone_query": "", '
                '"direct_reply": "Chào bạn! Tôi là Trợ lý Pháp lý. Bạn đang cần tra cứu quy định hay tình huống pháp luật nào?"}'
            )
        return (
            "<think>Follow-up about compensation</think>"
            '{"intent": "legal_query", '
            '"standalone_query": "Mức bồi thường khi người sử dụng lao động đơn phương chấm dứt HĐLĐ trái pháp luật", '
            '"direct_reply": ""}'
        )

    qp_llm = LegalQueryProcessor(enable_llm_router=True, llm_caller=fake_reasoning_router_llm)
    routed_hi = qp_llm.analyze(
        question="hi",
        history=[ChatMessage(role="user", content="Tôi bị công ty đuổi việc không lý do")],
    )
    assert routed_hi.intent == "chitchat"
    assert routed_hi.needs_retrieval is False
    assert "Trợ lý Pháp lý" in routed_hi.direct_reply

    routed_followup = qp_llm.analyze(
        question="Vậy mức bồi thường cụ thể ra sao?",
        history=[ChatMessage(role="user", content="Tôi bị công ty đuổi việc không lý do")],
    )
    assert routed_followup.intent == "legal_query"
    assert routed_followup.needs_retrieval is True
    assert "bồi thường" in routed_followup.standalone_query

    # 3. Kiểm tra Sparse BM25 sinh indices & values hợp lệ
    sparse = VietnameseBM25SparseEmbedding._fallback_hashed_bm25_tf("hợp_đồng lao_động điều 36 45/2019/qh14")
    assert len(sparse["indices"]) > 0
    assert len(sparse["indices"]) == len(sparse["values"])


def test_chitchat_short_circuits_qdrant_and_neo4j():
    """Khi LLM Router nhận diện tin nhắn là xã giao, hệ thống bỏ qua hoàn toàn Qdrant & Neo4j và không trích dẫn ép buộc."""
    from src.core.generator import LegalAnswerGenerator
    from src.core.retriever import LegalGraphRAGRetriever

    def fake_router(_messages):
        return (
            '{"intent": "chitchat", "standalone_query": "", '
            '"direct_reply": "Chào bạn! Rất vui được hỗ trợ bạn các vấn đề pháp luật Việt Nam."}'
        )

    qp = LegalQueryProcessor(enable_llm_router=True, llm_caller=fake_router)
    mock_qdrant = MagicMock()
    mock_neo4j = MagicMock()
    mock_embedder = MagicMock()

    retriever = LegalGraphRAGRetriever(
        query_processor=qp,
        embedder=mock_embedder,
        qdrant_client=mock_qdrant,
        neo4j_client=mock_neo4j,
    )
    analyzed, contexts = retriever.retrieve(
        query="hi",
        history=[ChatMessage(role="user", content="Hợp đồng không xác định thời hạn báo trước bao lâu?")],
    )

    assert analyzed.intent == "chitchat"
    assert contexts == []
    mock_qdrant.hybrid_search.assert_not_called()
    mock_neo4j.fetch_articles_with_1hop_context.assert_not_called()

    gen = LegalAnswerGenerator()
    reply = gen.generate(question="hi", contexts=contexts, analyzed=analyzed)
    assert "Chào bạn!" in reply

    # Kiểm tra bộ lọc streaming ẩn khối thinking nháp của model suy luận
    raw_tokens = iter(["Here's a thinking ", "process:\nAnalyzing...", "</think>\n\n", "Theo ", "Điều 35..."])
    filtered = "".join(LegalAnswerGenerator._filter_thinking_from_stream(raw_tokens))
    assert filtered == "Theo Điều 35..."


def test_fastapi_endpoints_with_mocks():
    app = create_app()

    mock_retriever = MagicMock()
    sample_ctx = RetrievedArticleContext(
        article_id="45_2019_QH14:Dieu_40",
        doc_id="45_2019_QH14",
        doc_title="BỘ LUẬT LAO ĐỘNG",
        doc_number="45/2019/QH14",
        chapter_title="Chương III: HỢP ĐỒNG LAO ĐỘNG",
        article_heading="Điều 40. Nghĩa vụ của người sử dụng lao động khi đơn phương chấm dứt HĐLĐ trái pháp luật",
        content="Điều 40. Phải nhận người lao động trở lại làm việc và bồi thường ít nhất 02 tháng tiền lương.",
        score=0.92,
        retrieval_source="vector_hybrid",
    )
    mock_retriever.search.return_value = SearchResponse(
        query="đuổi việc trái luật bồi thường thế nào",
        detected_articles=[],
        detected_doc_numbers=[],
        results=[sample_ctx],
    )
    mock_analyzed = MagicMock(
        standalone_query="đuổi việc trái luật bồi thường thế nào",
        intent="legal_query",
        needs_retrieval=True,
        direct_reply="",
    )
    mock_retriever.retrieve.return_value = (mock_analyzed, [sample_ctx])

    mock_generator = MagicMock()
    mock_generator.extract_citations.return_value = [
        LegalCitation(
            article_id=sample_ctx.article_id,
            doc_title=sample_ctx.doc_title,
            doc_number=sample_ctx.doc_number,
            article_heading=sample_ctx.article_heading,
            status=sample_ctx.status,
            retrieval_source=sample_ctx.retrieval_source,
        )
    ]
    mock_generator.generate.return_value = "Theo khoản 1 Điều 40 Bộ luật Lao động (45/2019/QH14), công ty phải bồi thường ít nhất 02 tháng tiền lương."

    mock_ingestor = MagicMock()
    mock_ingestor.ingest_file.return_value = IngestResponse(
        doc_id="45_2019_QH14",
        title="BỘ LUẬT LAO ĐỘNG",
        number="45/2019/QH14",
        chapters_count=3,
        sections_count=1,
        articles_count=7,
        clauses_count=15,
        relations_count=8,
        source_file="bo_luat_lao_dong_mau.txt",
    )

    app.dependency_overrides[get_retriever] = lambda: mock_retriever
    app.dependency_overrides[get_generator] = lambda: mock_generator
    app.dependency_overrides[get_ingestion_service] = lambda: mock_ingestor

    client = TestClient(app)

    # 1. Test /api/v1/search
    r_search = client.post("/api/v1/search", json={"query": "đuổi việc trái luật bồi thường thế nào", "top_k": 3})
    assert r_search.status_code == 200
    assert r_search.json()["results"][0]["article_id"] == "45_2019_QH14:Dieu_40"

    # 2. Test /api/v1/chat
    r_chat = client.post("/api/v1/chat", json={"question": "đuổi việc trái luật bồi thường thế nào", "stream": False})
    assert r_chat.status_code == 200
    body = r_chat.json()
    assert "Điều 40" in body["answer"]
    assert body["citations"][0]["doc_number"] == "45/2019/QH14"

    # 3. Test /api/v1/ingest/file
    with open(SAMPLE_LAW_PATH, "rb") as f:
        r_ing = client.post(
            "/api/v1/ingest/file",
            files={"file": ("bo_luat_lao_dong_mau.txt", f, "text/plain")},
        )
    assert r_ing.status_code == 200
    assert r_ing.json()["doc_id"] == "45_2019_QH14"


def test_qdrant_hybrid_rrf_and_graph_retriever_end_to_end(tmp_path):
    """Kiểm thử tích hợp thật với Qdrant In-Memory/Local Disk (Dense + Sparse BM25 RRF) + Neo4j 1-Hop."""
    from qdrant_client import QdrantClient

    from databases.qdrant_client import QdrantVectorClient
    from src.core.reranker import LegalCrossEncoderReranker
    from src.core.retriever import LegalGraphRAGRetriever

    chunker = ChunkingService(max_clause_chars=500)
    chunking_res = chunker.process_file(SAMPLE_LAW_PATH)

    # Dùng Qdrant in-memory thực tế (8 chiều giả lập cho Dense + Sparse BM25 thật từ pyvi)
    qdrant_wrapper = QdrantVectorClient.__new__(QdrantVectorClient)
    qdrant_wrapper.collection_name = "test_legal_clauses"
    qdrant_wrapper.dense_dim = 8
    qdrant_wrapper.mode = "local"
    qdrant_wrapper.client = QdrantClient(":memory:")
    qdrant_wrapper._collection_ready = False

    sparse_embedder = VietnameseBM25SparseEmbedding()
    sparse_vecs = sparse_embedder.embed([c.embedding_text for c in chunking_res.clauses])
    fake_dense_vecs = [[0.1] * 8 for _ in chunking_res.clauses]

    upserted = qdrant_wrapper.upsert_clauses(
        clauses=chunking_res.clauses,
        dense_vectors=fake_dense_vecs,
        sparse_vectors=sparse_vecs,
    )
    assert upserted == len(chunking_res.clauses)

    # Giả lập Neo4j trả về Điều 39 + mở rộng 1-hop sang Điều 36
    articles_by_id = {a.node_id: a.model_dump() for a in chunking_res.articles}
    mock_neo4j = MagicMock()
    mock_neo4j.find_direct_articles.return_value = []
    mock_neo4j.fetch_articles_with_1hop_context.side_effect = lambda article_ids, expand_graph=True: {
        "primary": [
            {"article": articles_by_id[aid], "amended_by": [], "guided_by": []}
            for aid in article_ids
            if aid in articles_by_id
        ],
        "referenced": [
            {
                "article": articles_by_id["45_2019_QH14:Dieu_36"],
                "referenced_from": ["Điều 39 (45/2019/QH14)"],
                "source_type": "graph_reference",
            }
        ],
    }

    mock_embedder = MagicMock()
    mock_embedder.encode_query.side_effect = lambda q: ([0.1] * 8, sparse_embedder.get_sparse_vector(q))

    retriever = LegalGraphRAGRetriever(
        embedder=mock_embedder,
        qdrant_client=qdrant_wrapper,
        neo4j_client=mock_neo4j,
        reranker=LegalCrossEncoderReranker(enabled=False),
    )

    analyzed, results = retriever.retrieve("tự ý bỏ việc 05 ngày làm việc liên tục bị chấm dứt hợp đồng", top_k=4)
    returned_ids = [r.article_id for r in results]
    assert "45_2019_QH14:Dieu_36" in returned_ids


def test_cross_document_semantic_parent_and_article_learning(tmp_path):
    """Kiểm thử Trụ cột 3: Tự động học cạnh [:ALIGNED_TOPIC] giữa các tầng Cha & [:ELABORATES] giữa Luật <-> Nghị định."""
    from qdrant_client import QdrantClient

    from databases.qdrant_client import QdrantVectorClient
    from src.core.generator import LegalAnswerGenerator
    from src.services.ingestion_service import LegalIngestionService

    chunker = ChunkingService()
    law_res = chunker.process_file(SAMPLE_LAW_PATH)

    decree_file = tmp_path / "nghi_dinh_145_mau.txt"
    decree_file.write_text(
        """CHÍNH PHỦ
Số: 145/2020/NĐ-CP
Hà Nội, ngày 14 tháng 12 năm 2020

NGHỊ ĐỊNH
QUY ĐỊNH CHI TIẾT VÀ HƯỚNG DẪN THI HÀNH MỘT SỐ ĐIỀU CỦA BỘ LUẬT LAO ĐỘNG VỀ ĐIỀU KIỆN LAO ĐỘNG VÀ QUAN HỆ LAO ĐỘNG

Căn cứ Bộ luật Lao động số 45/2019/QH14;

Chương II
HỢP ĐỒNG LAO ĐỘNG

Mục 2
CHẤM DỨT HỢP ĐỒNG LAO ĐỘNG

Điều 7. Ngành, nghề, công việc đặc thù và thời hạn báo trước khi đơn phương chấm dứt hợp đồng lao động
1. Ngành, nghề, công việc đặc thù gồm thành viên tổ bay, nhân viên kỹ thuật bảo dưỡng tàu bay, thuyền viên làm việc trên tàu Việt Nam hoạt động ở nước ngoài.
2. Khi người lao động làm ngành, nghề, công việc đặc thù đơn phương chấm dứt hợp đồng lao động không xác định thời hạn thì phải báo trước ít nhất 120 ngày.
""",
        encoding="utf-8",
    )

    qdrant_mem = QdrantVectorClient.__new__(QdrantVectorClient)
    qdrant_mem.collection_name = "test_multilayer_graph"
    qdrant_mem.dense_dim = 4
    qdrant_mem.mode = "local"
    qdrant_mem.client = QdrantClient(":memory:")
    qdrant_mem._collection_ready = False

    sparse_embedder = VietnameseBM25SparseEmbedding()

    # Giả lập vector Dense ngữ nghĩa: các đoạn nói về "hợp đồng lao động / chấm dứt / báo trước" có hướng gần [1, 0, 0, 0],
    # các đoạn khác có hướng [0, 1, 0, 0] để kiểm tra thuật toán học Cosine trên Qdrant.
    def semantic_fake_dense(text: str) -> list[float]:
        low = text.lower()
        if "chấm dứt hợp đồng" in low or "hợp đồng lao động" in low:
            return [0.98, 0.20, 0.0, 0.0]
        return [0.0, 0.98, 0.20, 0.0]

    mock_embedder = MagicMock()
    mock_embedder.encode_documents.side_effect = lambda texts, batch_size=32: (
        [semantic_fake_dense(t) for t in texts],
        sparse_embedder.embed(texts),
    )

    mock_neo4j = MagicMock()
    mock_neo4j.get_related_doc_ids.return_value = []
    mock_neo4j.upsert_semantic_edges.side_effect = lambda edges: len(edges)

    ingestor = LegalIngestionService(
        chunker=chunker,
        embedder=mock_embedder,
        neo4j_client=mock_neo4j,
        qdrant_client=qdrant_mem,
    )

    # 1. Nạp Bộ luật Lao động trước
    resp_law = ingestor.ingest_file(SAMPLE_LAW_PATH)
    assert resp_law.parent_topics_count >= 3
    assert resp_law.concepts_count >= 2

    # 2. Nạp Nghị định 145 sau -> phải tự động học được cả cạnh ALIGNED_TOPIC (tầng Cha) và ELABORATES (tầng Điều)
    resp_decree = ingestor.ingest_file(decree_file)
    assert resp_decree.learned_semantic_edges_count >= 2

    learned_edges = mock_neo4j.upsert_semantic_edges.call_args[0][0]
    rel_types = {e.relation_type for e in learned_edges}
    assert "ALIGNED_TOPIC" in rel_types
    assert "ELABORATES" in rel_types

    # Kiểm tra hiển thị Hồ sơ pháp lý có cả giải thích thuật ngữ LegalConcept & nhãn Cụ thể hóa liên văn bản
    dossier_str = LegalAnswerGenerator.format_legal_dossier(
        [
            RetrievedArticleContext(
                article_id="145_2020_ND_CP:Dieu_7",
                doc_title="NGHỊ ĐỊNH QUY ĐỊNH CHI TIẾT BỘ LUẬT LAO ĐỘNG",
                doc_number="145/2020/NĐ-CP",
                article_heading="Điều 7. Ngành, nghề, công việc đặc thù và thời hạn báo trước",
                content="Báo trước ít nhất 120 ngày đối với thành viên tổ bay.",
                retrieval_source="semantic_elaboration",
                referenced_from=["Điều 35 (45/2019/QH14)"],
                defined_concepts=["Người lao động là người làm việc cho người sử dụng lao động theo thỏa thuận."],
            )
        ]
    )
    assert "Quy định hướng dẫn / Cụ thể hóa liên văn bản" in dossier_str
    assert "Giải thích thuật ngữ pháp lý liên quan" in dossier_str

