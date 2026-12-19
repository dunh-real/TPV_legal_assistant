# TPV Legal Assistant — Vietnamese Legal GraphRAG (`Qdrant` + `Neo4j`)

Hệ thống **Trợ lý Tư vấn Pháp lý Tiếng Việt** sử dụng kiến trúc **Hybrid Vector Search (`Qdrant`) + Legal Knowledge Graph (`Neo4j`)** cùng cơ chế **Self-Ingestion** (chủ động nạp dữ liệu từ file `.txt`, `.md`, `.docx`, `.pdf`).

---

## Điểm nổi bật về Kiến trúc

1. **Chunking theo Cấu trúc Văn bản Pháp luật Việt Nam (`src/services/chunking_service.py`):**
   - Phân tách chuẩn theo `Văn bản -> Chương -> Mục -> Điều -> Khoản -> Điểm`.
   - **Lead-in Inheritance (Kế thừa câu dẫn):** Khi một `Khoản` dài có nhiều `Điểm` (`a)`, `b)`, ..., `đ)`), câu dẫn mở đầu của Khoản tự động được gắn vào từng Điểm để không bao giờ bị cụt ngữ cảnh.
   - **Contextual Header Injection:** Tự động tiêm đường dẫn `[Tên văn bản (Số hiệu) | Chương | Mục | Điều | Khoản]` vào văn bản trước khi tạo vector embedding.
   - **Adaptive Parent:** Tự động thu gọn các Điều khổng lồ (như *"Giải thích từ ngữ"*) về các Khoản khớp thay vì đổ hàng nghìn từ vào LLM.
2. **Legal Knowledge Graph trên `Neo4j` (`databases/neo4j_client.py`):**
   - Tự động quét Regex tiếng Việt để dựng các cạnh `[:REFERENCES]` (tham chiếu nội bộ & liên văn bản), `[:AMENDS]`, `[:GUIDES]`, `[:REPLACES]`.
   - Hỗ trợ **Stub Node (`MERGE`)**: nạp Luật hôm nay, tuần sau nạp Nghị định hướng dẫn thì hai văn bản tự động nối khớp đồ thị mà không cần nạp lại Luật cũ.
   - Truy vấn mở rộng ngữ cảnh **`1-hop`** tốc độ cao (`~10–25ms`), kết hợp **Cross-Encoder Reranker** cắt trần `Top-5` Điều luật trước khi đưa vào LLM.
3. **Hybrid Search Tiếng Việt trên `Qdrant` (`databases/qdrant_client.py`):**
   - **Dense Vector:** `AITeamVN/Vietnamese_Embedding` (`1024` chiều, chuẩn hóa Cosine).
   - **Sparse Vector:** BM25 kết hợp tách từ ghép tiếng Việt (`pyvi` + `Qdrant/bm25`), trộn điểm bằng **RRF (Reciprocal Rank Fusion)**.

---

## Cài đặt & Khởi chạy

### 1. Khởi động Qdrant & Neo4j qua Docker
```powershell
cd TPV_legal_assistant
Copy-Item .env.example .env
docker compose up -d
```
- **Qdrant Dashboard:** http://localhost:6333/dashboard
- **Neo4j Browser UI (xem đồ thị điều luật):** http://localhost:7474 *(Tài khoản mặc định: `neo4j` / `legal_password_2026`)*

### 2. Cài đặt môi trường Python (>= 3.12)
Dùng `uv` (khuyên dùng) hoặc `pip`:
```powershell
# Cách 1: Dùng uv
uv sync

# Cách 2: Dùng venv + pip chuẩn
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

### 3. Xem thử Chunking & Đồ thị (Không cần bật DB)
```powershell
python main.py preview-chunks ./data/raw/bo_luat_lao_dong_mau.txt --output ./output/preview.json
```

### 4. Tự nạp dữ liệu văn bản luật (Self-Ingestion)
Bỏ các file `.txt`, `.md`, `.docx`, `.pdf` vào thư mục `./data/raw/` rồi chạy:
```powershell
# Nạp cả thư mục
python main.py ingest ./data/raw

# Hoặc nạp 1 file lẻ kèm metadata tùy chọn
python main.py ingest ./data/raw/bo_luat_lao_dong_mau.txt --number "45/2019/QH14" --title "BỘ LUẬT LAO ĐỘNG"
```

### 5. Khởi chạy FastAPI Server
```powershell
python main.py serve --reload
```
Mở Swagger UI tại: **http://localhost:8000/docs**

Các API chính:
- `POST /api/v1/ingest/file` — Upload file văn bản luật trực tiếp qua API.
- `POST /api/v1/ingest/path` — Nạp file/thư mục có sẵn trên máy chủ.
- `POST /api/v1/search` — Tra cứu Hybrid + Neo4j 1-Hop trả về Điều luật & Điều tham chiếu tức thì.
- `POST /api/v1/chat` — Hỏi đáp tư vấn pháp lý kèm trích dẫn `citations` (hỗ trợ cả JSON & SSE Streaming).
- `GET /api/v1/graph/article/{node_id}` — Xem chi tiết các cạnh tham chiếu đi/đến của một Điều luật (VD: `45_2019_QH14:Dieu_39`).
- `GET /health` — Kiểm tra trạng thái Qdrant, Neo4j, Embedding và LLM.
