from functools import lru_cache

from ollama import Client as OllamaClient

from app.config import get_settings


@lru_cache
def get_ollama() -> OllamaClient:
    settings = get_settings()
    return OllamaClient(host=settings.ollama_host)
