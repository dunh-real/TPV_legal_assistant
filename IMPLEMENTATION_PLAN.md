# Kế hoạch Kiến trúc & Triển khai — TPV Legal Assistant (Enterprise Edition)

Tài liệu này trình bày kế hoạch mở rộng hệ thống **TPV Legal Assistant** từ nền tảng Legal GraphRAG hiện có (Qdrant + Neo4j + vLLM `Qwen/Qwen3.6-35B-A3B-FP8`) thành hệ thống Trợ lý Pháp lý Doanh nghiệp toàn diện với **3 kho tri thức/lưu trữ** và **3 nhóm tính năng cốt lõi**.

---

## 1. Kiến trúc Tổng thể (3 Kho Tri thức & 3 Luồng Nghiệp vụ)

```mermaid
flowchart TD
    UI["Web UI / API Gateway (FastAPI)"] --> Router["Semantic Intent & Tool Router (LLM)"]

    Router -->|Hỏi đáp đa nguồn| ChatEngine["Multi-Source Chat Engine"]
    Router -->|Upload 1..N file để rà soát| ReviewEngine["Document Audit & Review Engine"]
    Router -->|Soạn thảo theo Template| DraftEngine["Template Drafting Engine"]

    subgraph Storage["Hệ thống 3 Kho Lưu trữ & Tri thức"]
        K1["Kho 1: Văn bản Pháp luật\n(Qdrant: vietnamese_legal_clauses\n+ Neo4j Legal Graph)"]
        K2["Kho 2: Tài liệu Doanh nghiệp\n(Qdrant: enterprise_documents\n+ SQLite Metadata + storage/enterprise/)"]
        K3["Kho 3: Kho Template Văn bản\n(SQLite Schema + storage/templates/\n+ Qdrant: template_catalog)"]
    end

    ChatEngine --> K1
    ChatEngine --> K2
    ChatEngine --> LLM["vLLM: Qwen3.6-35B-A3B-FP8"]

    ReviewEngine --> Parser["Rich Parser (.docx XML / .pdf / .md)"]
    Parser --> FormatCheck["Format & Layout Checker\n(NĐ 30/2020 + Chuẩn Doanh nghiệp)"]
    Parser --> ConflictCheck["Legal & Policy Conflict Checker"]
    ConflictCheck --> K1
    ConflictCheck --> K2
    FormatCheck --> LLM
    ConflictCheck --> LLM

    DraftEngine --> K3
    DraftEngine --> K1
    DraftEngine --> K2
    DraftEngine --> DocxRender["DOCX Template Renderer\n(docxtpl — giữ nguyên format gốc)"]
```

---

## 2. Thiết kế 3 Kho Dữ liệu (Tách bạch rõ ràng, không nhiễu lẫn nhau)

| Kho dữ liệu | Mục đích | Vector Store (Qdrant) | Graph / Relational DB | File gốc trên Disk |
|---|---|---|---|---|
| **1. Văn bản Pháp luật** *(đã có)* | Bộ luật, Luật, Nghị định, Thông tư chuẩn nhà nước | `vietnamese_legal_clauses` (Hybrid Dense+BM25, 3 tầng: Clause / ParentTopic / ArticleSummary) | **Neo4j** (Hierarchy + `REFERENCES`, `AMENDS`, `GUIDES`, `ELABORATES`) | `storage/legal_docs/` |
| **2. Tài liệu Doanh nghiệp** *(mới)* | Nội quy lao động, Quy chế tài chính, Sổ tay nhân viên, SOP, Hợp đồng nội bộ, Quyết định công ty | `enterprise_documents` (Hybrid Dense+BM25, metadata: `doc_id`, `category`, `department`, `version`, `effective_date`, `access_scope`) | **SQLite** (`databases/app_metadata.db` — bảng `enterprise_docs`) | `storage/enterprise_docs/` |
| **3. Kho Template Văn bản** *(mới)* | Mẫu HĐLĐ, Quyết định bổ nhiệm/kỷ luật, Công văn, Biên bản họp, Thỏa thuận bảo mật (NDA)... | `template_catalog` (embedding mô tả & tên mẫu để AI tự chọn mẫu khi user yêu cầu bằng ngôn ngữ tự nhiên) | **SQLite** (bảng `templates` + JSON schema biến điền `variables_schema`) | `storage/templates/` |

> [!IMPORTANT]
> **Tại sao tách riêng collection Qdrant cho Tài liệu Doanh nghiệp?**
> - Văn bản pháp luật có cấu trúc cứng (`Chương -> Mục -> Điều -> Khoản -> Điểm`) và cần Neo4j Graph.
> - Tài liệu doanh nghiệp đa dạng hơn (bảng biểu Word, PDF nội quy, quy trình theo đề mục, chính sách nội bộ) nên cần **Section/Markdown-Table Chunking** riêng, đồng thời cho phép người dùng bật/tắt phạm vi tìm kiếm (chỉ luật / chỉ nội bộ / cả hai) và tránh việc quy chế nội bộ ghi đè nguồn luật chính thống khi đối chiếu pháp lý.

---

## 3. Chi tiết Thiết kế 3 Tính năng Cốt lõi

### Tính năng A — Chatbot Đa nguồn (Thông thường + Doanh nghiệp + Pháp luật)

Nâng cấp [src/core/query_processor.py](file:///home/abc/long_workspace/TPV_legal_assistant/src/core/query_processor.py) và [src/core/generator.py](file:///home/abc/long_workspace/TPV_legal_assistant/src/core/generator.py):

1. **Mở rộng Semantic Query Router** từ 4 nhãn cũ sang **6 nhãn ý định**:
   - `chitchat`: chào hỏi, xã giao → trả lời trực tiếp.
   - `general_knowledge`: kiến thức thông thường (nghiệp vụ nhân sự, giải thích khái niệm quản trị, soạn email ngắn, hỏi đáp phổ thông...) → **trả lời trực tiếp bằng LLM** (không từ chối kiểu `out_of_domain` cứng nhắc như trước).
   - `legal_query`: câu hỏi pháp luật → truy xuất **Kho 1 (Legal GraphRAG)**.
   - `enterprise_query`: câu hỏi về quy định/chính sách/tài liệu công ty → truy xuất **Kho 2 (Enterprise RAG)**.
   - `hybrid_legal_enterprise`: câu hỏi cần đối chiếu cả hai (VD: *"Chính sách nghỉ phép của công ty mình có thấp hơn Bộ luật Lao động không?"*) → truy xuất song song **Kho 1 + Kho 2**, hợp nhất hồ sơ có phân tách nhãn rõ ràng `[CĂN CỨ PHÁP LUẬT]` và `[TÀI LIỆU NỘI BỘ DOANH NGHIỆP]`.
   - `draft_from_template`: người dùng muốn tạo văn bản từ mẫu trong chat → gợi ý mẫu phù hợp từ **Kho 3** hoặc điều hướng sang luồng điền thông tin.
2. **Hiển thị nguồn trích dẫn phân màu trên UI**:
   - Badge **Xanh Navy / Vàng**: trích dẫn từ Văn bản Pháp luật (bấm vào mở Neo4j Graph).
   - Badge **Xanh Ngọc (Teal)**: trích dẫn từ Tài liệu Doanh nghiệp (bấm vào xem đoạn gốc + tải file).
   - Cho phép người dùng chọn chế độ nguồn ở thanh Chat (`Tự động` / `Pháp luật` / `Nội bộ DN` / `Kiến thức chung`).

---

### Tính năng B — Upload 1 hoặc Nhiều File để Đọc, Tóm tắt, Check Format & Check Xung đột Pháp lý

Xây dựng module mới `src/services/document_review_service.py` + API `POST /api/v1/review/analyze`:

1. **Hỗ trợ Upload 1 hoặc nhiều file cùng lúc** (`.docx`, `.pdf`, `.txt`, `.md`):
   - Nếu upload nhiều file (VD: *Hợp đồng lao động* + *Phụ lục lương* + *Thỏa thuận bảo mật*), hệ thống đọc từng file **và** thực hiện **đối chiếu chéo (Cross-Document Consistency Check)** xem các file có mâu thuẫn ngày tháng, số tiền, chức danh hay điều khoản với nhau không.
2. **Pipeline Rà soát 4 tầng (Structured JSON Report)**:
   - **Tầng 1 — Tóm tắt nội dung (Executive Summary)**:
     - Loại văn bản, các bên tham gia, phạm vi, quyền & nghĩa vụ chính, các mốc thời gian & giá trị tài chính quan trọng.
   - **Tầng 2 — Kiểm tra Format & Layout (`src/services/format_checker.py`)**:
     - **Kiểm tra cấu trúc & hình thức bằng Rule + XML Inspection** (đặc biệt chính xác với `.docx` qua `python-docx`):
       - Font chữ (chuẩn Times New Roman theo Nghị định 30/2020/NĐ-CP hoặc bộ chuẩn cấu hình), cỡ chữ, giãn dòng, căn lề trang (trên/dưới/trái/phải).
       - Quốc hiệu, Tiêu ngữ, Tên cơ quan/doanh nghiệp, Số & ký hiệu văn bản, Địa danh & ngày tháng năm, Chức danh & chữ ký/con dấu.
       - Tính nhất quán của đánh số thứ tự (`Điều 1, 2, 3...`, `Khoản 1, 2...`, `Điểm a, b, c...` — phát hiện nhảy số, trùng số, thiếu mục).
       - Phát hiện placeholder bị bỏ sót chưa điền (`...`, `[Điền vào đây]`, `{{...}}`, `XXX`).
     - Chấm điểm Format (thang 100) + liệt kê chi tiết từng lỗi theo vị trí (đoạn/mục) và cách sửa.
   - **Tầng 3 — Kiểm tra Xung đột & Tuân thủ Pháp luật (Legal Conflict Audit)**:
     - Tự động tách văn bản upload thành các **Điều khoản / Mệnh đề có ý nghĩa pháp lý** (clause extraction).
     - Với từng điều khoản quan trọng, truy vấn **Kho 1 (Legal GraphRAG)** (và tùy chọn **Kho 2 — Nội quy doanh nghiệp**).
     - Dùng LLM đánh giá đối chiếu từng điều khoản theo 4 mức độ:
       - `CONFLICT` (Trái luật / Vô hiệu — mức độ Cao): VD quy định thử việc 90 ngày cho vị trí không phải quản lý doanh nghiệp, hoặc tự ý trừ lương > 30%, hoặc đơn phương chấm dứt khi nghỉ 3 ngày.
       - `WARNING` (Rủi ro / Mập mờ / Thiếu điều kiện — mức độ Trung bình).
       - `MISSING` (Thiếu điều khoản bắt buộc theo luật — VD HĐLĐ thiếu mức lương, thời giờ làm việc, BHXH).
       - `COMPLIANT` (Phù hợp quy định).
     - Mỗi phát hiện đều bắt buộc kèm: **Đoạn trích nguyên văn trong file upload** + **Căn cứ pháp luật bị xung đột (Khoản – Điều – Văn bản)** + **Đề xuất câu chữ sửa lại**.
   - **Tầng 4 — Đối chiếu chéo nhiều file** *(khi upload ≥ 2 file)*: phát hiện mâu thuẫn thông tin giữa các file đính kèm.
3. **Tích hợp ngay trong Chat & Tab Rà soát chuyên biệt**:
   - Có tab **"Rà soát Tài liệu"** hiển thị báo cáo đẹp dạng bảng/thẻ (Tóm tắt · Điểm Format · Danh sách Xung đột Pháp lý có filter theo mức độ nghiêm trọng · Xuất báo cáo Markdown/Word).
   - Đồng thời cho phép **đính kèm file trực tiếp ngay trong khung Chat** (nút kẹp giấy 📎) để hỏi tiếp về file vừa rà soát.

---

### Tính năng C — Kho Template Văn bản & AI Soạn thảo theo Template

Xây dựng module `src/services/template_service.py` + `src/services/drafting_service.py`:

1. **Quản lý & Lưu trữ Template (`.docx`, `.md`, `.txt`)**:
   - Người dùng upload file template lên hệ thống (gắn tên mẫu, nhóm văn bản: *Hợp đồng*, *Quyết định*, *Công văn*, *Biên bản*, *Thông báo*, mô tả ngắn).
   - **Tự động nhận diện biến điền (Placeholder Auto-Detection)**:
     - Hỗ trợ cả cú pháp chuẩn `{{ten_bien}}` (Jinja2 / `docxtpl`) lẫn các mẫu doanh nghiệp hay dùng sẵn như `[Họ và tên]`, `……….` (dấu chấm lửng) — AI tự sinh danh sách trường cần điền (`key`, `label`, `type`, `required`, `example`) để người dùng xác nhận/chỉnh sửa 1 lần lúc lưu template.
   - Lưu file gốc vào `storage/templates/{template_id}.{ext}`, lưu schema vào SQLite và index mô tả vào Qdrant `template_catalog`.
2. **Luồng AI Soạn thảo theo Template**:
   - **Bước 1 — Chọn mẫu**: Chọn trực tiếp từ Kho Template, hoặc gõ yêu cầu (VD: *"Tạo quyết định chấm dứt HĐLĐ cho anh Nguyễn Văn A, phòng Kỹ thuật, nghỉ từ 01/01/2027"*), AI tự gợi ý template phù hợp nhất.
   - **Bước 2 — Thu thập & Suy luận dữ liệu điền**:
     - Người dùng có thể nhập mô tả tự do bằng tiếng Việt (hoặc điền Form trực tiếp, hoặc đính kèm file thông tin nhân sự).
     - LLM trích xuất giá trị vào JSON theo `variables_schema` của template; nếu thiếu trường bắt buộc, AI liệt kê rõ các trường còn thiếu để hỏi người dùng.
     - **Kiểm tra tuân thủ pháp luật trước khi xuất**: tự động rà soát nhanh các giá trị nhạy cảm (thời hạn báo trước, mức lương tối thiểu, căn cứ pháp lý trích dẫn trong mẫu) dựa trên Kho Pháp luật.
   - **Bước 3 — Render giữ nguyên 100% layout gốc**:
     - Với template `.docx`: dùng thư viện `docxtpl` để thay thế biến mà **giữ nguyên hoàn toàn font, bảng, header/footer, logo, căn lề, khung chữ ký** của doanh nghiệp.
     - Với template `.md`/`.txt`: render trực tiếp và hỗ trợ xuất ra `.docx` chuẩn format hành chính.
   - **Bước 4 — Xem trước & Tải về**: Xem trước nội dung trên UI, chỉnh sửa nhanh nếu cần, và tải file `.docx` hoàn chỉnh về máy.

---

## 4. Kế hoạch Triển khai theo Giai đoạn (Phased Roadmap)

### Giai đoạn 1 — Nền tảng Lưu trữ & Kho Tài liệu Doanh nghiệp (SQLite + Qdrant `enterprise_documents`)
- Tạo `databases/metadata_db.py` (SQLite: bảng `enterprise_docs`, `templates`, `review_history`).
- Tạo `src/services/enterprise_ingestion_service.py`: parser & chunker chuyên cho tài liệu doanh nghiệp (giữ ngữ cảnh heading & bảng biểu `.docx`/`.pdf`), lưu vào Qdrant collection `enterprise_documents`.
- Thêm API quản lý Kho Doanh nghiệp: `POST /api/v1/enterprise/ingest`, `GET /api/v1/enterprise/documents`, `DELETE /api/v1/enterprise/documents/{doc_id}`.

### Giai đoạn 2 — Nâng cấp Chatbot Đa nguồn (Thông thường + Doanh nghiệp + Pháp luật)
- Mở rộng `LegalQueryProcessor` hỗ trợ 6 intent (`general_knowledge`, `enterprise_query`, `hybrid_legal_enterprise`, `legal_query`, `chitchat`, `draft_from_template`).
- Tạo `src/core/multi_source_retriever.py` truy xuất song song Legal GraphRAG + Enterprise RAG và hợp nhất kết quả có gắn nhãn nguồn.
- Cập nhật `LegalAnswerGenerator` và `/api/v1/chat` (thêm tham số `knowledge_scope: "auto" | "legal" | "enterprise" | "general"`).

### Giai đoạn 3 — Tính năng Rà soát File đính kèm (Summary + Format Check + Legal Conflict Check)
- Tạo `src/services/format_checker.py` (kiểm tra layout/thể thức `.docx` theo XML & cấu trúc văn bản hành chính NĐ 30/2020/NĐ-CP).
- Tạo `src/services/document_review_service.py` (hỗ trợ 1 hoặc nhiều file: Tóm tắt → Check Format → Tách điều khoản & Đối chiếu xung đột với Kho Pháp luật + Kho Doanh nghiệp → Đối chiếu chéo giữa các file).
- Thêm API `POST /api/v1/review/analyze` và `GET /api/v1/review/history`.

### Giai đoạn 4 — Kho Template & AI Soạn thảo Văn bản
- Thêm thư viện `docxtpl` vào `pyproject.toml` và cài vào `.venv`.
- Tạo `src/services/template_service.py` (upload, auto-extract placeholder, CRUD template, preview).
- Tạo `src/services/drafting_service.py` (AI chọn template, bóc tách biến từ prompt người dùng, rà soát pháp lý nhanh, render `.docx` giữ nguyên định dạng gốc).
- Thêm API `/api/v1/templates/*` và `/api/v1/draft/*` (kèm endpoint tải file `.docx`).

### Giai đoạn 5 — Nâng cấp Giao diện Web UI & Kiểm thử End-to-End
- Nâng cấp `static/` thành 5 khu vực rõ ràng:
  1. **Tư vấn Đa nguồn** (chọn phạm vi tri thức + đính kèm file nhanh + citation phân màu Pháp luật / Doanh nghiệp).
  2. **Rà soát Tài liệu** (upload nhiều file, xem điểm Format, bảng Xung đột Pháp lý theo mức độ Cao/Trung bình/Thấp + đề xuất sửa).
  3. **Soạn thảo theo Template** (chọn mẫu hoặc mô tả nhu cầu → điền/chỉnh biến → xem trước & tải `.docx`).
  4. **Kho Tri thức & Template** (quản lý gọn 3 tab con: *Văn bản Pháp luật*, *Tài liệu Doanh nghiệp*, *Kho Template*).
  5. **Tra cứu & Đồ thị Pháp lý** (giữ nguyên Hybrid Search + Neo4j SVG Graph Inspector).
- Viết bộ test `pytest` cho từng module mới và kiểm thử thực tế trên dữ liệu mẫu (HĐLĐ có lỗi format + điều khoản trái luật, nội quy công ty, template `.docx`).

---

## 5. Điểm cần xác nhận trước khi bắt đầu triển khai

1. **Chuẩn kiểm tra Format / Layout**: Bạn muốn ưu tiên kiểm tra theo **Nghị định 30/2020/NĐ-CP** (thể thức văn bản hành chính Việt Nam: Times New Roman, lề 2–3cm, Quốc hiệu – Tiêu ngữ, Số hiệu, Chữ ký...) hay cho phép doanh nghiệp **cấu hình bộ quy chuẩn riêng** (font, cỡ chữ, lề, header/footer)? *(Mặc định kế hoạch hỗ trợ sẵn NĐ 30/2020 + file cấu hình chuẩn doanh nghiệp tùy chỉnh được).*
2. **Phạm vi Database cho Metadata**: Dùng **SQLite** tích hợp sẵn (nhẹ, không cần cấu hình thêm) hay dùng **PostgreSQL** (`aipm-postgres` đang chạy trên server)?
3. **Thứ tự ưu tiên triển khai**: Bạn muốn tôi triển khai **trọn gói lần lượt từ Giai đoạn 1 → 5**, hay ưu tiên làm trước một tính năng cụ thể nào (VD: Rà soát file trước hoặc Template trước)?
