"""Application settings, loaded from environment variables and an optional .env file.

pydantic-settings maps each field to an env var of the same name (case-insensitive),
validates types, and keeps secrets wrapped in SecretStr so they don't leak into logs.
"""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: Literal["dev", "test", "prod"] = "dev"

    # HTTP API authentication: callers send it in the X-API-Key header. Optional in dev;
    # with APP_ENV=prod the API refuses to start without one (see api/security.py).
    api_key: SecretStr | None = None

    @field_validator("api_key", mode="before")
    @classmethod
    def _empty_key_is_no_key(cls, value: object) -> object:
        # `API_KEY=` (as in .env.example) means "not set". Without this it would be an empty
        # key, and every request would be refused.
        return None if isinstance(value, str) and not value.strip() else value

    database_url: str = "postgresql+psycopg://servicedesk:servicedesk@localhost:5432/servicedesk"

    llm_provider: Literal["openai", "azure"] = "openai"

    # OpenAI
    openai_api_key: SecretStr | None = None
    openai_chat_model: str = "gpt-5.4-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Azure OpenAI
    azure_openai_endpoint: str | None = None
    azure_openai_api_key: SecretStr | None = None
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str | None = None
    azure_openai_embedding_deployment: str | None = None

    # Embeddings. The dimension must match the vector(N) column in the database.
    embedding_dimensions: int = 1536
    embedding_batch_size: int = 100

    # Chunking (measured in tokens, the unit embedding models and LLMs work in)
    chunk_max_tokens: int = 500
    chunk_overlap_tokens: int = 50

    # Answers (RAG)
    rag_top_k: int = 5  # sources given to the model per question
    # Refuse without calling the model when the best source is less similar than this.
    # Measured with text-embedding-3-small on our KB: on-topic questions 0.49-0.77,
    # off-topic 0.08-0.28. Re-measure if you change the embedding model.
    rag_min_similarity: float = 0.35
    # gpt-5 family: "none" | "low" | "medium" | "high" (supported values vary by model).
    # Leave empty for models without reasoning (e.g. gpt-4o-mini), which reject the parameter.
    llm_reasoning_effort: str | None = "low"
    llm_timeout_seconds: float = 60

    # Agent (LangGraph)
    agent_max_tool_rounds: int = 5  # tool rounds per message before the model must answer
    agent_history_messages: int = 40  # most recent messages sent to the model each call


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (read the environment once per process)."""
    return Settings()
