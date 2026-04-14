import logging
import os
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from supabase import Client as SupabaseClient

from app.auth import get_current_user
from app.config import Settings
from app.deps import settings_dep, supabase_dep
from app.schemas.ledger import LedgerEntry, ManualEntryIn
from app.services.storage import upload_to_media_bucket

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/ledger",
    tags=["ledger"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=list[LedgerEntry])
def list_ledger(
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
    wedding_id: Annotated[str, Query(..., description="Wedding to scope results to")],
) -> list[LedgerEntry]:
    response = (
        supabase.table("ledger")
        .select("*")
        .eq("wedding_id", wedding_id)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data or []


@router.post("/manual", response_model=LedgerEntry, status_code=201)
def create_manual_entry(
    body: ManualEntryIn,
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
) -> LedgerEntry:
    payload = {
        "wedding_id": body.wedding_id,
        "amount": body.amount,
        "extracted_name": body.extracted_name.strip(),
        "entry_type": body.entry_type,
        "status": "COMPLETED",
    }
    response = supabase.table("ledger").insert(payload).execute()
    rows = response.data or []
    if not rows:
        raise HTTPException(status_code=500, detail="Insert returned no rows")
    return rows[0]


@router.post("/snap", response_model=LedgerEntry, status_code=201)
async def create_snap_entry(
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
    settings: Annotated[Settings, Depends(settings_dep)],
    wedding_id: str = Form(..., min_length=1),
    amount: int = Form(..., ge=0),
    file: UploadFile = File(...),
) -> LedgerEntry:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    ext = os.path.splitext(file.filename or "")[1] or ".jpg"
    try:
        public_url = upload_to_media_bucket(
            supabase,
            settings.media_bucket,
            contents,
            prefix="snap",
            extension=ext,
            content_type=file.content_type or "image/jpeg",
        )
    except Exception as exc:
        logger.exception("Snap upload failed")
        raise HTTPException(status_code=502, detail=f"Upload failed: {exc}") from exc

    payload = {
        "wedding_id": wedding_id,
        "amount": amount,
        "status": "PENDING",
        "entry_type": "ENVELOPE",
        "media_url": public_url,
        "guest_id": None,
        "extracted_name": None,
    }
    response = supabase.table("ledger").insert(payload).execute()
    rows = response.data or []
    if not rows:
        raise HTTPException(status_code=500, detail="Insert returned no rows")
    return rows[0]


@router.post("/voice", response_model=LedgerEntry, status_code=201)
async def create_voice_entry(
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
    settings: Annotated[Settings, Depends(settings_dep)],
    wedding_id: str = Form(..., min_length=1),
    file: UploadFile = File(...),
) -> LedgerEntry:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    ext = os.path.splitext(file.filename or "")[1] or ".webm"
    try:
        public_url = upload_to_media_bucket(
            supabase,
            settings.media_bucket,
            contents,
            prefix="voice",
            extension=ext,
            content_type=file.content_type or "audio/webm",
        )
    except Exception as exc:
        logger.exception("Voice upload failed")
        raise HTTPException(status_code=502, detail=f"Upload failed: {exc}") from exc

    payload = {
        "wedding_id": wedding_id,
        "amount": 0,
        "extracted_name": None,
        "entry_type": "VOICE",
        "status": "PENDING",
        "media_url": public_url,
    }
    response = supabase.table("ledger").insert(payload).execute()
    rows = response.data or []
    if not rows:
        raise HTTPException(status_code=500, detail="Insert returned no rows")
    return rows[0]
