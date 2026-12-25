import argparse
import json
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from databases.neo4j_client import get_neo4j_client
from databases.postgres_client import get_postgres_client
from src.api.routes import router
from src.core.config import get_settings

STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    get_neo4j_client().close()
    get_postgres_client().close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="0.3.0",
        description="Hệ thống Trợ lý Pháp lý & Tài liệu Doanh nghiệp (Enterprise GraphRAG + Document Audit + Template Drafting)",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_ui():
            return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()


def _cmd_serve(args: argparse.Namespace) -> None:
    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=args.host or settings.api_host,
        port=args.port or settings.api_port,
        reload=args.reload,
    )


def _cmd_ingest(args: argparse.Namespace) -> None:
    from src.models.schemas import IngestMetadataOverride
    from src.services.ingestion_service import LegalIngestionService

    target = Path(args.path)
    service = LegalIngestionService()
    override = IngestMetadataOverride(
        title=args.title,
        number=args.number,
        doc_type=args.doc_type,
        effective_date=args.effective_date,
    )

    if target.is_dir():
        results = service.ingest_directory(target)
    else:
        results = [service.ingest_file(target, override=override)]

    print(f"\nĐã nạp thành công {len(results)} văn bản vào Neo4j & Qdrant:")
    for res in results:
        print(
            f" - [{res.number}] {res.title} | "
            f"{res.chapters_count} Chương, {res.sections_count} Mục ({res.parent_topics_count} Parent Vectors), "
            f"{res.articles_count} Điều, {res.clauses_count} Khoản/Điểm, "
            f"{res.concepts_count} Khái niệm, {res.relations_count} Cạnh Cấu trúc/Tham chiếu, "
            f"{res.learned_semantic_edges_count} Cạnh Ngữ nghĩa tự học"
        )


def _cmd_preview_chunks(args: argparse.Namespace) -> None:
    from src.services.chunking_service import ChunkingService

    chunker = ChunkingService()
    result = chunker.process_file(args.file)

    print(f"=== VĂN BẢN: {result.document.title} ({result.document.number}) ===")
    print(f"Doc ID     : {result.document.doc_id}")
    print(f"Loại VB    : {result.document.doc_type}")
    print(f"Hiệu lực   : {result.document.effective_date} ({result.document.expiration_date})")
    print(
        f"Thống kê   : {len(result.chapters)} Chương | {len(result.sections)} Mục | "
        f"{len(result.parent_topics)} Parent Topics | {len(result.articles)} Điều | "
        f"{len(result.clauses)} Child Clauses | {len(result.concepts)} LegalConcepts | "
        f"{len(result.next_article_edges)} Cạnh NEXT_ARTICLE | {len(result.relations)} Cạnh Tham chiếu"
    )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(result.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Đã lưu kết quả preview JSON tại: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TPV Legal Assistant CLI (Qdrant + Neo4j GraphRAG)")
    subparsers = parser.add_subparsers(dest="command")

    # 1. serve
    serve_p = subparsers.add_parser("serve", help="Khởi chạy FastAPI Server")
    serve_p.add_argument("--host", type=str, default=None)
    serve_p.add_argument("--port", type=int, default=None)
    serve_p.add_argument("--reload", action="store_true")

    # 2. ingest
    ingest_p = subparsers.add_parser("ingest", help="Tự nạp file hoặc thư mục văn bản luật vào Neo4j & Qdrant")
    ingest_p.add_argument("path", type=str, help="Đường dẫn tới file (.txt/.md/.docx/.pdf) hoặc thư mục")
    ingest_p.add_argument("--title", type=str, default=None, help="Ghi đè tên văn bản (tùy chọn)")
    ingest_p.add_argument("--number", type=str, default=None, help="Ghi đè số hiệu văn bản (tùy chọn)")
    ingest_p.add_argument("--doc-type", type=str, default=None, help="Loại văn bản (Bộ luật, Luật, Nghị định...)")
    ingest_p.add_argument("--effective-date", type=str, default=None, help="Ngày có hiệu lực")

    # 3. preview-chunks
    prev_p = subparsers.add_parser("preview-chunks", help="Xem thử kết quả Chunking & Graph không cần bật DB")
    prev_p.add_argument("file", type=str, help="Đường dẫn file văn bản luật cần kiểm tra")
    prev_p.add_argument("--output", type=str, default=None, help="File JSON lưu chi tiết kết quả (tùy chọn)")

    args = parser.parse_args()
    if args.command == "ingest":
        _cmd_ingest(args)
    elif args.command == "preview-chunks":
        _cmd_preview_chunks(args)
    else:
        if not hasattr(args, "host"):
            args.host = None
            args.port = None
            args.reload = False
        _cmd_serve(args)


if __name__ == "__main__":
    main()
