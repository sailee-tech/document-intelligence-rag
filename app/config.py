"""All tunable settings. Override with environment variables or a .env file."""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    llm_provider: str = "extractive"  # "extractive" (no token) or "huggingface"
    llm_model: str = "openai/gpt-oss-120b"
    hf_token: str = ""
    multi_query: bool = True  # only used with an LLM

    parent_size: int = 1500
    child_size: int = 400
    child_overlap: int = 60
    candidates: int = 20   # per retriever, per query
    top_k: int = 4         # passages sent to the LLM
    rrf_k: int = 60
    min_score: float = 0.05  # reranker probability below this = "not found"

    storage_dir: str = "storage"
    max_upload_mb: int = 20
