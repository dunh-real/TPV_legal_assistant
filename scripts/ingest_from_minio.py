import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from minio import Minio

# Đảm bảo import được src/ và databases/ khi chạy trực tiếp từ scripts/
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.config import get_settings
from src.models.schemas import IngestMetadataOverride
from src.services.ingestion_service import LegalIngestionService


def _build_override_from_meta(meta: dict) -> IngestMetadataOverride:
    """Chuyển metadata.json (crawl từ VBPL) sang IngestMetadataOverride."""
    status = str(meta.get("tinh_trang_hieu_luc") or "").strip()
    ngay_het = str(meta.get("ngay_het_hieu_luc") or "").strip()
    expiration = status or ngay_het or "Đang có hiệu lực"
    if status.lower() == "còn hiệu lực":
        expiration = "Đang có hiệu lực"

    return IngestMetadataOverride(
        title=str(meta.get("ten_van_ban") or meta.get("trich_yeu") or "").strip() or None,
        number=str(meta.get("so_ky_hieu") or "").strip() or None,
        doc_type=str(meta.get("loai_van_ban") or "").strip() or None,
        promulgation_date=str(meta.get("ngay_ban_hanh") or "").strip() or None,
        effective_date=str(meta.get("ngay_co_hieu_luc") or "").strip() or None,
        expiration_date=expiration,
    )


def _list_doc_prefixes(client: Minio, bucket: str, base_prefix: str, categories: list[str]) -> list[str]:
    """Liệt kê tất cả prefix văn bản (VD: van-ban-trung-uong/bo-luat/45-2019-QH14_139264/)."""
    doc_prefixes: list[str] = []
    for cat in categories:
        cat_prefix = f"{base_prefix.rstrip('/')}/{cat.strip('/')}/"
        for obj in client.list_objects(bucket, prefix=cat_prefix, recursive=False):
            if obj.is_dir:
                doc_prefixes.append(obj.object_name)
    return doc_prefixes


def _pick_source_object(client: Minio, bucket: str, doc_prefix: str) -> Optional[tuple[str, str]]:
    """
    Chọn file nguồn tốt nhất trong thư mục văn bản trên MinIO:
    1. Ưu tiên content.txt
    2. Fallback sang .docx rồi .pdf trong files/
    Trả về (object_name, extension) hoặc None.
    """
    objects = [o.object_name for o in client.list_objects(bucket, prefix=doc_prefix, recursive=True) if not o.is_dir]
    txt_obj = f"{doc_prefix}content.txt"
    if txt_obj in objects:
        return txt_obj, ".txt"

    docx_candidates = [o for o in objects if "/files/" in o and o.lower().endswith(".docx")]
    if docx_candidates:
        return docx_candidates[0], ".docx"

    pdf_candidates = [o for o in objects if "/files/" in o and o.lower().endswith(".pdf")]
    if pdf_candidates:
        return pdf_candidates[0], ".pdf"

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch ingest văn bản pháp luật từ MinIO vào Neo4j & Qdrant")
    parser.add_argument("--endpoint", default=os.getenv("MINIO_ENDPOINT", "127.0.0.1:9010"))
    parser.add_argument("--access-key", default=os.getenv("MINIO_ACCESS_KEY", "long_admin"))
    parser.add_argument("--secret-key", default=os.getenv("MINIO_SECRET_KEY", "long_minio_2026"))
    parser.add_argument("--secure", action="store_true", default=False)
    parser.add_argument("--bucket", default="legal-data")
    parser.add_argument("--prefix", default="van-ban-trung-uong")
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["bo-luat", "luat", "nghi-dinh", "thong-tu"],
        help="Danh sách nhóm cần nạp theo thứ tự ưu tiên",
    )
    parser.add_argument("--limit", type=int, default=0, help="Giới hạn số văn bản nạp (0 = không giới hạn)")
    parser.add_argument("--checkpoint", default="storage/minio_ingest_done.txt")
    parser.add_argument("--error-log", default="storage/minio_ingest_errors.jsonl")
    parser.add_argument("--reset-checkpoint", action="store_true")
    parser.add_argument(
        "--disable-semantic-linking",
        action="store_true",
        help="Tắt tự học cạnh ngữ nghĩa khi nạp số lượng lớn để tăng tốc độ",
    )
    args = parser.parse_args()

    settings = get_settings()
    if args.disable_semantic_linking:
        settings.enable_semantic_cross_linking = False

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reset_checkpoint and checkpoint_path.exists():
        checkpoint_path.unlink()

    done_set: set[str] = set()
    if checkpoint_path.exists():
        done_set = {ln.strip() for ln in checkpoint_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    error_log_path = Path(args.error_log)
    error_log_path.parent.mkdir(parents=True, exist_ok=True)

    minio_client = Minio(
        args.endpoint,
        access_key=args.access_key,
        secret_key=args.secret_key,
        secure=args.secure,
    )

    print(f"Đang liệt kê văn bản từ minio://{args.endpoint}/{args.bucket}/{args.prefix} (categories={args.categories})...")
    all_prefixes = _list_doc_prefixes(minio_client, args.bucket, args.prefix, args.categories)
    pending = [p for p in all_prefixes if p not in done_set]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"Tổng tìm thấy: {len(all_prefixes)} | Đã nạp trước đó: {len(done_set)} | Sẽ nạp lần này: {len(pending)}")
    if not pending:
        return

    ingestion_service = LegalIngestionService()
    ok_count = 0
    skip_count = 0
    err_count = 0
    t0 = time.time()

    with tempfile.TemporaryDirectory() as tmp_dir, open(checkpoint_path, "a", encoding="utf-8") as ck_f, open(
        error_log_path, "a", encoding="utf-8"
    ) as err_f:
        tmp_root = Path(tmp_dir)
        for idx, doc_prefix in enumerate(pending, start=1):
            try:
                picked = _pick_source_object(minio_client, args.bucket, doc_prefix)
                if not picked:
                    skip_count += 1
                    continue

                obj_name, ext = picked
                meta_dict: dict = {}
                meta_obj = f"{doc_prefix}metadata.json"
                try:
                    resp = minio_client.get_object(args.bucket, meta_obj)
                    meta_dict = json.loads(resp.read().decode("utf-8"))
                    resp.close()
                    resp.release_conn()
                except Exception:
                    meta_dict = {}

                override = _build_override_from_meta(meta_dict) if meta_dict else None
                local_file = tmp_root / f"doc_{idx}{ext}"
                minio_client.fget_object(args.bucket, obj_name, str(local_file))

                res = ingestion_service.ingest_file(local_file, override=override)
                local_file.unlink(missing_ok=True)

                ck_f.write(doc_prefix + "\n")
                ck_f.flush()
                ok_count += 1
                print(
                    f"[{idx}/{len(pending)}] OK: [{res.number}] {res.title[:60]} "
                    f"({res.articles_count} Điều, {res.clauses_count} Khoản)"
                )
            except Exception as exc:
                err_count += 1
                err_f.write(json.dumps({"prefix": doc_prefix, "error": str(exc)}, ensure_ascii=False) + "\n")
                err_f.flush()
                print(f"[{idx}/{len(pending)}] ERR: {doc_prefix} -> {exc}")

    elapsed = round(time.time() - t0, 1)
    print(f"\nHoàn tất trong {elapsed}s: Thành công={ok_count}, Bỏ qua={skip_count}, Lỗi={err_count}")


if __name__ == "__main__":
    main()
