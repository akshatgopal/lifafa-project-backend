from fastapi import Depends
from ollama import Client as OllamaClient
from supabase import Client as SupabaseClient

from app.clients.ollama_client import get_ollama
from app.clients.supabase_client import get_supabase
from app.config import Settings, get_settings


def supabase_dep() -> SupabaseClient:
    return get_supabase()


def ollama_dep() -> OllamaClient:
    return get_ollama()


def settings_dep() -> Settings:
    return get_settings()


SupabaseDep = Depends(supabase_dep)
OllamaDep = Depends(ollama_dep)
SettingsDep = Depends(settings_dep)
