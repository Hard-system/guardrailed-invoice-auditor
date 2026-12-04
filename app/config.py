from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Identity(BaseModel):
    tenant_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    role: Literal["reviewer", "uploader"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: SecretStr = SecretStr("sqlite+aiosqlite:///./data/audit.db")
    checkpoint_url: SecretStr = SecretStr("sqlite:///./data/checkpoints.db")
    auth_tokens: dict[str, Identity] = Field(default_factory=dict, repr=False)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr = SecretStr("")
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b"
    llm_api_key: SecretStr = SecretStr("")
    embedding_provider: Literal["ollama", "openai", "tei"] | None = None
    embedding_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    embedding_dimensions: int = Field(default=768, ge=1, le=65536)
    embedding_api_key: SecretStr = SecretStr("")
    upload_dir: Path = Path("data/uploads")
    docling_artifacts_path: Path | None = None
    allow_model_downloads: bool = True

    @model_validator(mode="before")
    @classmethod
    def empty_path(cls, values):
        if isinstance(values, dict) and values.get("docling_artifacts_path") == "":
            values["docling_artifacts_path"] = None
        return values

    @model_validator(mode="after")
    def validate_auth(self):
        if not self.auth_tokens or any(len(key) < 32 for key in self.auth_tokens):
            raise ValueError("AUTH_TOKENS must contain cryptographically random keys of at least 32 characters")
        return self
