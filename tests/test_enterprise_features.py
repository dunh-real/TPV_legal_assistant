from pathlib import Path
from unittest.mock import MagicMock

from docx import Document
from docx.shared import Pt
from fastapi.testclient import TestClient

from main import create_app
from src.api.routes import get_document_review_service, get_drafting_service
from src.core.generator import LegalAnswerGenerator
from src.core.multi_source_retriever import MultiSourceRetriever
from src.models.schemas import (
    CorporateStyleProfile,
    EnterpriseDocMetadata,
    RetrievedArticleContext,
    TemplateRecord,
)
from src.services.document_review_service import DocumentReviewService
from src.services.drafting_service import DraftingService
from src.services.embedding_service import VietnameseBM25SparseEmbedding
from src.services.enterprise_ingestion_service import EnterpriseIngestionService
from src.services.format_checker import EnterpriseFormatChecker
from src.services.template_service import TemplateService


def _create_sample_enterprise_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("1. Quy định làm việc & Phụ cấp", level=1)
    p1 = doc.add_paragraph("Nhân viên làm việc từ thứ 2 đến thứ 6 tại văn phòng công ty.")
    p1.runs[0].font.name = "Arial"
    p1.runs[0].font.size = Pt(11)

    tbl = doc.add_table(rows=2, cols=3)
    tbl.rows[0].cells[0].text = "Cấp bậc"
    tbl.rows[0].cells[1].text = "Phụ cấp ăn trưa"
    tbl.rows[0].cells[2].text = "Ghi chú"
    tbl.rows[1].cells[0].text = "Nhân viên"
    tbl.rows[1].cells[1].text = "1.000.000 VNĐ/tháng"
    tbl.rows[1].cells[2].text = "Áp dụng toàn công ty"
    doc.save(str(path))


def test_enterprise_docx_parsing_and_table_preserving_chunking(tmp_path):
    docx_path = tmp_path / "noi_quy_mau.docx"
    _create_sample_enterprise_docx(docx_path)

    blocks = EnterpriseIngestionService.parse_enterprise_file_to_blocks(docx_path)
    assert any(b_type == "heading" and "Quy định làm việc" in txt for b_type, txt in blocks)
    table_blocks = [txt for b_type, txt in blocks if b_type == "table"]
    assert len(table_blocks) == 1
    assert "| Cấp bậc | Phụ cấp ăn trưa | Ghi chú |" in table_blocks[0]

    meta = EnterpriseDocMetadata(
        doc_id="ENT_NQLD_2026_1_0",
        title="Nội quy lao động 2026",
        doc_code="NQLD-2026",
        category="Nội quy",
        department="Nhân sự",
        version="1.0",
    )
    svc = EnterpriseIngestionService.__new__(EnterpriseIngestionService)
    sections, clauses = svc.chunk_enterprise_blocks(meta, blocks)
    assert len(sections) >= 1
    assert any("1.000.000 VNĐ/tháng" in cl.raw_text for cl in clauses)
    assert all("[Nội quy lao động 2026" in cl.embedding_text for cl in clauses)


def test_enterprise_format_checker_corporate_profile(tmp_path):
    # Kiểm thử RuleEngine đọc từ config/rules/chung.yaml (nguyên tắc nhất quán với chính nó)
    bad_docx = tmp_path / "hop_dong_nhat_quan_loi.docx"
    doc = Document()
    # Mở đầu bằng đoạn quá dài (> 150 ký tự) -> kích hoạt structure.title
    p_long_title = doc.add_paragraph("A" * 165)
    p_long_title.runs[0].font.name = "Times New Roman"
    p_long_title.runs[0].font.size = Pt(13)

    # Nhảy cấp tiêu đề bằng Heading Style (Heading 1 -> Heading 3) và 1 mục trống cuối tài liệu
    doc.add_heading("1. Mục chính", level=1)
    doc.add_heading("1.1.1. Mục con nhảy cấp", level=3)

    # 4 đoạn nội dung chính dùng Times New Roman 13pt (>= 60% chuẩn) + 1 đoạn lệch sang Comic Sans MS 10pt
    for idx in range(4):
        p = doc.add_paragraph(f"Đoạn nội dung chuẩn số {idx + 1} quy định chi tiết về điều kiện làm việc tại doanh nghiệp.")
        p.runs[0].font.name = "Times New Roman"
        p.runs[0].font.size = Pt(13)

    p_diff = doc.add_paragraph("Đoạn văn bị copy-paste từ nguồn khác nên bị lệch phông chữ và cỡ chữ.")
    p_diff.runs[0].font.name = "Comic Sans MS"
    p_diff.runs[0].font.size = Pt(10)
    doc.add_heading("2. Mục trống không có nội dung", level=1)
    doc.save(str(bad_docx))

    checker = EnterpriseFormatChecker()
    report = checker.audit_file(bad_docx)
    rule_codes = {iss.rule_code for iss in report.issues}

    assert report.has_format_info is True
    assert "structure.title" in rule_codes
    assert "structure.heading_levels" in rule_codes
    assert "structure.empty_section" in rule_codes
    assert "consistency.font" in rule_codes
    assert "consistency.size_pt" in rule_codes
    assert "consistency.first_line_indent_mm" in rule_codes
    assert "administrative.national_header" in rule_codes
    assert "administrative.signature_block" in rule_codes

    # Kiểm thử file .txt: nhóm consistency.* và page.* phải được đánh dấu skipped
    txt_file = tmp_path / "plain_doc.txt"
    txt_file.write_text("# Tiêu đề văn bản\n\nNội dung văn bản thuần túy.\n", encoding="utf-8")
    txt_report = checker.audit_file(txt_file)
    assert txt_report.has_format_info is False
    assert {g["group"] for g in txt_report.skipped_groups} == {"consistency.*", "page.*"}


def test_mechanical_spell_checker_and_verify_findings():
    from src.services.document_review_service import verify_findings
    from src.services.spell_mechanic_checker import MechanicalSpellChecker

    checker = MechanicalSpellChecker()
    sample = (
        "Nhân viên làm  việc tại công ty ,phải tuân thủ nội quy;đồng thời luôn luôn đúng giờ (theo quy định. CCCD: {{so_cccd}}\n"
        "a) Khoản này hợp lệ."
    )
    findings = checker.check_text(sample)
    codes = {f.rule_code for f in findings}
    assert "thua_dau_cach" in codes
    assert "cach_truoc_dau_cau" in codes
    assert "thieu_cach_sau_dau_cau" in codes
    assert "ngoac_khong_dong" in codes
    assert "placeholder_chua_dien" in codes
    # 'luôn luôn' nằm trong whitelist cho_phep của lap_tu nên không bị báo oan
    assert "lap_tu" not in codes

    # Kiểm tra verify_findings chống bịa quote
    raw_llm = [
        {"type": "grammar", "severity": "warning", "quote": "Nhân viên làm  việc", "suggest": "Nhân viên làm việc", "reason": "Thừa cách"},
        {"type": "logic", "severity": "warning", "quote": "Câu này không hề tồn tại trong văn bản", "suggest": "...", "reason": "Bịa"},
    ]
    verified = verify_findings(sample, raw_llm, source="review_llm", valid_types={"grammar", "wording", "logic", "missing"})
    assert len(verified) == 1
    assert verified[0].start >= 0
    assert verified[0].type == "grammar"


def test_template_extraction_and_docxtpl_drafting(tmp_path):
    tpl_path = tmp_path / "hdld_template.docx"
    doc = Document()
    doc.add_paragraph("CÔNG TY TNHH TPV")
    doc.add_paragraph("HỢP ĐỒNG LAO ĐỘNG")
    doc.add_paragraph("Họ và tên người lao động: {{ho_ten}}")
    doc.add_paragraph("Chức danh: {{chuc_danh}}")
    doc.add_paragraph("Mức lương chính: {{muc_luong}}")
    doc.save(str(tpl_path))

    # 1. Tự động trích xuất biến từ file .docx
    extracted_vars = TemplateService.extract_variables_from_file(tpl_path)
    keys = [v.key for v in extracted_vars]
    assert keys == ["ho_ten", "chuc_danh", "muc_luong"]

    # 2. Render giữ nguyên định dạng gốc bằng docxtpl
    mock_tpl_service = MagicMock()
    mock_tpl_service.get_template.return_value = TemplateRecord(
        template_id="TPL_HDLD_01",
        name="Hợp đồng lao động chuẩn",
        category="Hợp đồng",
        file_ext=".docx",
        file_path=str(tpl_path),
        variables_schema=extracted_vars,
    )
    drafting = DraftingService(
        template_service=mock_tpl_service,
        qdrant=MagicMock(),
        embedder=MagicMock(),
        generator=MagicMock(),
        multi_retriever=MagicMock(),
    )
    drafting.drafts_dir = tmp_path / "drafts"
    drafting.drafts_dir.mkdir(parents=True, exist_ok=True)

    res = drafting.draft_document(
        user_prompt="",
        template_id="TPL_HDLD_01",
        explicit_variables={
            "ho_ten": "Nguyễn Văn An",
            "chuc_danh": "Kỹ sư AI",
            "muc_luong": "25.000.000 VNĐ/tháng",
        },
        run_compliance_check=False,
    )
    assert res.status == "READY"
    assert "Nguyễn Văn An" in res.preview_text
    assert "Kỹ sư AI" in res.preview_text
    out_file = drafting.get_draft_file_path(res.draft_id)
    assert out_file is not None and out_file.exists()


def test_multi_source_retriever_citations_and_review_endpoint(tmp_path):
    legal_ctx = RetrievedArticleContext(
        article_id="45_2019_QH14:Dieu_113",
        doc_title="BỘ LUẬT LAO ĐỘNG",
        doc_number="45/2019/QH14",
        article_heading="Điều 113. Nghỉ hằng năm",
        content="Người lao động làm việc đủ 12 tháng thì được nghỉ hằng năm 12 ngày làm việc.",
        retrieval_source="vector_hybrid",
    )
    ent_ctx = {
        "doc_id": "ENT_NQLD_2026",
        "doc_title": "Sổ tay nhân viên TPV",
        "doc_code": "STNV-2026",
        "section_id": "ENT_NQLD_2026:SEC_2",
        "section_title": "Chế độ nghỉ phép năm",
        "content": "Công ty cho phép nhân viên nghỉ phép năm 14 ngày/năm.",
        "status": "Đang có hiệu lực",
    }
    citations = MultiSourceRetriever.build_citations([legal_ctx], [ent_ctx])
    assert [c.source_type for c in citations] == ["LAW", "ENTERPRISE"]

    # Kiểm tra endpoint /api/v1/review/analyze với mock
    app = create_app()
    sample_txt = tmp_path / "du_thao_hd.txt"
    sample_txt.write_text("CÔNG TY ABC\nĐiều 1. Thử việc 90 ngày đối với nhân viên kinh doanh.\n", encoding="utf-8")

    mock_pg = MagicMock()
    mock_pg.get_style_profile.return_value = CorporateStyleProfile()
    mock_rev = DocumentReviewService(
        postgres=mock_pg,
        multi_retriever=MagicMock(),
        generator=LegalAnswerGenerator(),
        format_checker=EnterpriseFormatChecker(),
    )
    mock_rev._summarize_document = lambda fn, txt: ("Hợp đồng lao động", "Tóm tắt thử nghiệm", ["Công ty ABC"])
    mock_rev._audit_clauses_against_knowledge = lambda fn, cl, check_enterprise_policy=True: []
    app.dependency_overrides[get_document_review_service] = lambda: mock_rev

    client = TestClient(app)
    with open(sample_txt, "rb") as f:
        resp = client.post(
            "/api/v1/review/analyze",
            files=[("files", ("du_thao_hd.txt", f, "text/plain"))],
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["files_count"] == 1
    assert data["file_results"][0]["filename"] == "du_thao_hd.txt"


def test_parallel_hybrid_retrieval_and_enterprise_reranker():
    from src.core.query_processor import AnalyzedQuery, LegalQueryProcessor, PlannedToolCall
    from src.core.reranker import LegalCrossEncoderReranker

    # 1. Kiểm tra Enterprise Reranker chấm điểm & lọc ngưỡng
    reranker = LegalCrossEncoderReranker(enabled=False)
    ent_items = [
        {"section_id": "S1", "doc_title": "Sổ tay", "section_title": "Nghỉ phép", "content": "14 ngày", "score": 0.4},
        {"section_id": "S2", "doc_title": "Quy chế", "section_title": "Thưởng Tết", "content": "Tháng 13", "score": 0.9},
    ]
    reranked = reranker.rerank_enterprise_contexts("thưởng tết", ent_items, top_k=1)
    assert len(reranked) == 1
    assert reranked[0]["section_id"] == "S2"

    # 2. Kiểm tra LLM Dynamic Planner tự quyết định gọi 2 tool song song (không hard-code từ khóa)
    mock_qp = MagicMock(spec=LegalQueryProcessor)
    planned_aq = AnalyzedQuery(
        original_query="Nghỉ cưới được nghỉ mấy ngày và hỗ trợ bao nhiêu?",
        standalone_query="Quy định số ngày nghỉ kết hôn theo luật | Mức hỗ trợ kết hôn của công ty",
        detected_articles=[],
        detected_doc_numbers=[],
        effective_doc_filter=None,
        intent="hybrid_legal_enterprise",
        tool_calls=[
            PlannedToolCall(tool="search_vietnamese_law", query="Quy định số ngày nghỉ kết hôn theo luật"),
            PlannedToolCall(tool="search_enterprise_docs", query="Mức hỗ trợ kết hôn của công ty"),
        ],
    )
    mock_qp.plan_retrieval.return_value = planned_aq

    mock_legal_ret = MagicMock()
    mock_legal_ret.retrieve.return_value = (
        planned_aq,
        [
            RetrievedArticleContext(
                article_id="45_2019_QH14:Dieu_115",
                doc_title="BỘ LUẬT LAO ĐỘNG",
                doc_number="45/2019/QH14",
                article_heading="Điều 115. Nghỉ việc riêng",
                content="Kết hôn: nghỉ 03 ngày hưởng nguyên lương.",
                retrieval_source="vector_hybrid",
            )
        ],
    )
    mock_embedder = MagicMock()
    mock_embedder.encode_query.return_value = ([0.1] * 8, {"indices": [1], "values": [1.0]})
    mock_qdrant = MagicMock()
    mock_qdrant.hybrid_search_enterprise.return_value = [
        {
            "section_id": "ENT_STNV:SEC_1",
            "doc_id": "ENT_STNV",
            "doc_title": "Sổ tay nhân viên",
            "doc_code": "STNV-2026",
            "section_title": "Phúc lợi hiếu hỉ",
            "raw_text": "Công ty mừng cưới nhân viên 2.000.000 VNĐ.",
            "score": 0.88,
        }
    ]
    mock_neo4j = MagicMock()
    mock_neo4j.list_documents.return_value = []
    mock_neo4j.fetch_enterprise_hierarchical_context.return_value = []
    mock_pg = MagicMock()
    mock_pg.list_enterprise_docs.return_value = []

    msr = MultiSourceRetriever(
        legal_retriever=mock_legal_ret,
        query_processor=mock_qp,
        embedder=mock_embedder,
        qdrant=mock_qdrant,
        neo4j=mock_neo4j,
        postgres=mock_pg,
        reranker=reranker,
    )
    bundle = msr.retrieve_multi_source("Nghỉ cưới được nghỉ mấy ngày và hỗ trợ bao nhiêu?")
    assert bundle["scope_used"] == "hybrid"
    assert len(bundle["legal_contexts"]) == 1
    assert len(bundle["enterprise_contexts"]) == 1
    assert bundle["legal_contexts"][0].article_id == "45_2019_QH14:Dieu_115"
    assert bundle["enterprise_contexts"][0]["section_id"] == "ENT_STNV:SEC_1"


def test_chat_sessions_endpoints_with_mock_postgres():
    from databases.postgres_client import get_postgres_client

    app = create_app()
    mock_pg = MagicMock()
    mock_pg.list_chat_sessions.return_value = [
        {"session_id": "CHAT_1", "title": "Hỏi về nghỉ phép", "knowledge_scope": "auto", "message_count": 2}
    ]
    mock_pg.upsert_chat_session.return_value = {
        "session_id": "CHAT_1",
        "title": "Hỏi về nghỉ phép",
        "knowledge_scope": "auto",
        "message_count": 2,
    }
    mock_pg.get_chat_session.return_value = {
        "session_id": "CHAT_1",
        "title": "Hỏi về nghỉ phép",
        "knowledge_scope": "auto",
        "messages": [{"role": "user", "content": "Nghỉ phép năm?"}],
    }
    mock_pg.rename_chat_session.return_value = True
    mock_pg.delete_chat_session.return_value = True

    app.dependency_overrides[get_postgres_client] = lambda: mock_pg
    client = TestClient(app)

    assert client.post("/api/v1/chat/sessions", json={"session_id": "CHAT_1", "title": "Hỏi về nghỉ phép"}).status_code == 200
    assert client.get("/api/v1/chat/sessions").json()["sessions"][0]["session_id"] == "CHAT_1"
    assert client.get("/api/v1/chat/sessions/CHAT_1").json()["title"] == "Hỏi về nghỉ phép"
    assert client.patch("/api/v1/chat/sessions/CHAT_1", json={"title": "Tên mới"}).status_code == 200
    assert client.delete("/api/v1/chat/sessions/CHAT_1").status_code == 200
