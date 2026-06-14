"""Central configuration, loaded from the .env file via pydantic-settings.

Everything tunable (provider, model, chunk size, top_k, paths) lives here so the
rest of the code never hard-codes a value. This is what makes the system
"provider-agnostic" and easy to talk about in an interview.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains this `src/` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All runtime settings. Values come from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ----- LLM provider selection -----
    llm_provider: str = "groq"  # groq | openai | google | ollama

    # ----- Provider credentials / models -----
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"

    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    google_api_key: str = ""
    google_model: str = "gemini-1.5-flash"

    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"

    # ----- Embeddings (free, local) -----
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ----- Chunking + retrieval -----
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4

    # ----- LLM generation -----
    temperature: float = 0.0

    # ----- Storage -----
    vectorstore_dir: str = "vectorstore/chroma"
    papers_dir: str = "data/papers"
    collection_name: str = "papers"

    @property
    def vectorstore_path(self) -> Path:
        """Absolute path to the Chroma persistence directory."""
        return PROJECT_ROOT / self.vectorstore_dir

    @property
    def papers_path(self) -> Path:
        """Absolute path to the folder where downloaded PDFs are stored."""
        return PROJECT_ROOT / self.papers_dir


# A single shared settings instance imported everywhere else.
settings = Settings()
