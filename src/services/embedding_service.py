import hashlib
import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Any, Optional

from src.core.config import get_settings


def tokenize_vietnamese_legal_text(text: str) -> str:
    """
    Tách từ ghép tiếng Việt (VD: 'hợp_đồng lao_động', 'đơn_phương chấm_dứt')
    giúp BM25 Sparse Vector bắt đúng thuật ngữ pháp lý và số hiệu điều khoản.
    """
    try:
        from pyvi import ViTokenizer

        return ViTokenizer.tokenize(text)
    except Exception:
        return text


class LocalDenseEmbedding:
    """Tạo Dense Vector ngữ nghĩa tiếng Việt với AITeamVN/Vietnamese_Embedding (1024 chiều)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_folder: Optional[str] = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        settings = get_settings()
        self.model_name = model_name or settings.dense_model_name
        self.cache_folder = cache_folder or settings.model_cache_dir
        os.makedirs(self.cache_folder, exist_ok=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
            cache_folder=self.cache_folder,
        )

    def get_model_name(self) -> str:
        return self.model_name

    def get_dense_vector(self, query: str) -> list[float]:
        embedding = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding.tolist()

    def embed(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 64,
        )
        return embeddings.tolist()


class VietnameseBM25SparseEmbedding:
    """
    Tạo Sparse Vector BM25 cho tiếng Việt (kết hợp tách từ ghép pyvi + FastEmbed Qdrant/bm25).
    Có cơ chế fallback BM25-TF băm cục bộ nếu chạy trong môi trường offline chưa tải kịp ONNX BM25.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        cache_folder: Optional[str] = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.sparse_model_name
        self.cache_folder = cache_folder or settings.model_cache_dir
        os.makedirs(self.cache_folder, exist_ok=True)

        self._fastembed_model: Any = None
        try:
            from fastembed import SparseTextEmbedding

            self._fastembed_model = SparseTextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_folder,
            )
        except Exception:
            self._fastembed_model = None

    def get_sparse_vector(self, query: str) -> dict[str, list]:
        results = self.embed([query])
        return results[0] if results else {"indices": [], "values": []}

    def embed(self, texts: list[str], batch_size: int = 64) -> list[dict[str, list]]:
        if not texts:
            return []

        segmented_texts = [tokenize_vietnamese_legal_text(t) for t in texts]

        if self._fastembed_model is not None:
            sparse_list = list(self._fastembed_model.embed(segmented_texts, batch_size=batch_size))
            return [
                {
                    "indices": vec.indices.tolist(),
                    "values": vec.values.tolist(),
                }
                for vec in sparse_list
            ]

        return [self._fallback_hashed_bm25_tf(t) for t in segmented_texts]

    @staticmethod
    def _fallback_hashed_bm25_tf(segmented_text: str, k1: float = 1.5) -> dict[str, list]:
        tokens = re.findall(r"[a-zA-Z0-9_À-ỹ/]+", segmented_text.lower())
        if not tokens:
            return {"indices": [], "values": []}

        counts = Counter(tokens)
        index_weights: dict[int, float] = {}
        for tok, tf in counts.items():
            # Băm ổn định vào không gian 32-bit dương cho Qdrant Sparse Vector
            digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest()
            idx = int.from_bytes(digest, "big") & 0x7FFFFFFF
            weight = ((k1 + 1.0) * tf) / (k1 + tf) * (1.2 if "_" in tok or any(c.isdigit() for c in tok) else 1.0)
            index_weights[idx] = max(index_weights.get(idx, 0.0), round(math.log1p(weight), 4))

        sorted_items = sorted(index_weights.items())
        return {
            "indices": [i for i, _ in sorted_items],
            "values": [v for _, v in sorted_items],
        }


# Giữ alias tương thích ngược với code cũ
LocalSparseEmbedding = VietnameseBM25SparseEmbedding


class HybridEmbeddingService:
    """Facade quản lý đồng thời Dense + Sparse Embedding (lazy-loading, tiết kiệm RAM/VRAM)."""

    def __init__(
        self,
        dense_embedder: Optional[LocalDenseEmbedding] = None,
        sparse_embedder: Optional[VietnameseBM25SparseEmbedding] = None,
    ):
        self._dense = dense_embedder
        self._sparse = sparse_embedder

    @property
    def dense(self) -> LocalDenseEmbedding:
        if self._dense is None:
            self._dense = LocalDenseEmbedding()
        return self._dense

    @property
    def sparse(self) -> VietnameseBM25SparseEmbedding:
        if self._sparse is None:
            self._sparse = VietnameseBM25SparseEmbedding()
        return self._sparse

    def encode_query(self, query: str) -> tuple[list[float], dict[str, list]]:
        dense_vec = self.dense.get_dense_vector(query)
        sparse_vec = self.sparse.get_sparse_vector(query)
        return dense_vec, sparse_vec

    def encode_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
    ) -> tuple[list[list[float]], list[dict[str, list]]]:
        dense_vecs = self.dense.embed(texts, batch_size=batch_size)
        sparse_vecs = self.sparse.embed(texts, batch_size=batch_size)
        return dense_vecs, sparse_vecs


@lru_cache
def get_embedding_service() -> HybridEmbeddingService:
    return HybridEmbeddingService()
