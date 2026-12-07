import os
from dataclasses import dataclass
from dotenv import load_dotenv
load_dotenv()

@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./data/reviewguard.db")
    chroma_dir: str = os.getenv("CHROMA_DIR", "./data/vector_store")
    source_dir: str = os.getenv("SOURCE_DIR", "./data/ingested_sources")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "220"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))
    reranker_model: str = os.getenv("RERANKER_MODEL", "")
    max_vector_distance: float = float(os.getenv("MAX_VECTOR_DISTANCE", "0.65"))
    relative_score_floor: float = float(os.getenv("RELATIVE_SCORE_FLOOR", "0.75"))
    classify_batch_size: int = int(os.getenv("CLASSIFY_BATCH_SIZE", "25"))
    assess_batch_size: int = int(os.getenv("ASSESS_BATCH_SIZE", "5"))
settings = Settings()
