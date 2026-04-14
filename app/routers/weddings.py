from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from supabase import Client as SupabaseClient

from app.auth import get_current_user
from app.deps import supabase_dep
from app.schemas.wedding import Wedding, WeddingCreate

router = APIRouter(
    prefix="/weddings",
    tags=["weddings"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=list[Wedding])
def list_weddings(
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
) -> list[Wedding]:
    response = (
        supabase.table("weddings")
        .select("*")
        .order("created_at", desc=True)
        .execute()
    )
    return response.data or []


@router.post("", response_model=Wedding, status_code=201)
def create_wedding(
    body: WeddingCreate,
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
) -> Wedding:
    payload: dict = {"event_name": body.event_name.strip()}
    if body.event_date is not None:
        payload["event_date"] = body.event_date.isoformat()

    response = supabase.table("weddings").insert(payload).execute()
    rows = response.data or []
    if not rows:
        raise HTTPException(status_code=500, detail="Insert returned no rows")
    return rows[0]
