from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App & API
    app_name: str = "TPV Legal Assistant"
    app_env: str = "development"
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Qdrant
    qdrant_mode: Literal["server", "local"] = "server"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    qdrant_local_path: str = "./databases/qdrant_data"
    qdrant_collection: str = "vietnamese_legal_clauses"
    qdrant_enterprise_collection: str = "enterprise_documents"
    qdrant_template_collection: str = "template_catalog"

    # PostgreSQL (Metadata: Enterprise Docs, Templates, Review History, Style Profiles)
    postgres_dsn: str = "postgresql://aipm:aipm@localhost:5432/tpv_legal_assistant"

    # Storage Paths & External Rules
    storage_dir: str = "./storage"
    rules_dir: str = "./config/rules"

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "legal_password_2026"
    neo4j_database: str = "neo4j"

    # Embedding & Reranker Models
    dense_model_name: str = "AITeamVN/Vietnamese_Embedding"
    dense_vector_dim: int = 1024
    sparse_model_name: str = "Qdrant/bm25"
    enable_reranker: bool = True
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    model_cache_dir: str = "./model_cache"

    # Chunking & GraphRAG Retrieval Parameters
    max_clause_chars: int = 900
    adaptive_parent_max_words: int = 1200
    search_top_k_clauses: int = 20
    graph_max_hops: int = 1
    final_top_k_articles: int = 5
    enable_llm_query_router: bool = True
    reranker_min_score: float = -3.5
    enable_semantic_cross_linking: bool = True
    parent_topic_similarity_threshold: float = 0.78
    article_elaborates_similarity_threshold: float = 0.76

    # LLM Generation
    llm_provider: Literal["ollama", "openai_compatible"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"



@lru_cache
def get_settings() -> Settings:
    return Settings()
