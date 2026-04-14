import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from ollama import Client as OllamaClient
from supabase import Client as SupabaseClient

from app.auth import get_current_user
from app.config import Settings
from app.deps import ollama_dep, settings_dep, supabase_dep
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat import ask_munshi

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(get_current_user)],
)


@router.post("", response_model=ChatResponse)
def chat(
    body: ChatRequest,
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
    ollama: Annotated[OllamaClient, Depends(ollama_dep)],
    settings: Annotated[Settings, Depends(settings_dep)],
) -> ChatResponse:
    ledger_resp = (
        supabase.table("ledger")
        .select("*")
        .eq("wedding_id", body.wedding_id)
        .order("created_at", desc=True)
        .limit(200)
        .execute()
    )
    guests_resp = (
        supabase.table("guests")
        .select("*")
        .eq("wedding_id", body.wedding_id)
        .order("created_at", desc=True)
        .limit(200)
        .execute()
    )

    try:
        answer = ask_munshi(
            client=ollama,
            model=settings.ollama_model,
            question=body.question,
            ledger=ledger_resp.data or [],
            guests=guests_resp.data or [],
        )
    except Exception as exc:
        logger.exception("Chat call failed")
        raise HTTPException(status_code=502, detail=f"Ollama failed: {exc}") from exc

    if not answer:
        raise HTTPException(status_code=502, detail="Ollama returned an empty answer")

    return ChatResponse(answer=answer)
