from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    supabase_url: str = Field(alias="SUPABASE_URL")
    supabase_service_role_key: str = Field(alias="SUPABASE_SERVICE_ROLE_KEY")

    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_agent_model: str = Field(default="gemma4:31b-cloud", alias="OLLAMA_MODEL")
    # NOTE: must be a model with native Ollama tool-calling support. Gemma
    # variants (gemma2/gemma3) emit ```tool_code``` markdown instead and break
    # the agent. Verified-good options: llama3.1:8b, qwen2.5:14b, mistral-nemo.
    agent_recursion_limit: int = Field(default=5, alias="AGENT_RECURSION_LIMIT")

    poll_interval_seconds: float = Field(default=5.0, alias="POLL_INTERVAL_SECONDS")
    guest_match_threshold: int = Field(default=85, alias="GUEST_MATCH_THRESHOLD")

    media_bucket: str = Field(default="media", alias="MEDIA_BUCKET")
    cors_origins: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
