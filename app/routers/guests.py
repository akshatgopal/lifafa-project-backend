from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from supabase import Client as SupabaseClient

from app.auth import get_current_user
from app.deps import supabase_dep
from app.schemas.guest import Guest, GuestBulkIn, GuestBulkOut, GuestCreate

router = APIRouter(
    prefix="/guests",
    tags=["guests"],
    dependencies=[Depends(get_current_user)],
)


@router.get("", response_model=list[Guest])
def list_guests(
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
    wedding_id: Annotated[str, Query(..., description="Wedding to scope results to")],
) -> list[Guest]:
    response = (
        supabase.table("guests")
        .select("*")
        .eq("wedding_id", wedding_id)
        .order("created_at", desc=True)
        .execute()
    )
    return response.data or []


@router.post("", response_model=Guest, status_code=201)
def create_guest(
    body: GuestCreate,
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
) -> Guest:
    payload = {
        "wedding_id": body.wedding_id,
        "name": body.name.strip(),
        "relation": (body.relation or "").strip() or None,
        "phone": (body.phone or "").strip() or None,
        "address": (body.address or "").strip() or None,
    }
    response = supabase.table("guests").insert(payload).execute()
    rows = response.data or []
    if not rows:
        raise HTTPException(status_code=500, detail="Insert returned no rows")
    return rows[0]


@router.post("/bulk", response_model=GuestBulkOut, status_code=201)
def bulk_upsert_guests(
    body: GuestBulkIn,
    supabase: Annotated[SupabaseClient, Depends(supabase_dep)],
) -> GuestBulkOut:
    if not body.rows:
        return GuestBulkOut(inserted=0)

    payload = [
        {
            "wedding_id": body.wedding_id,
            "name": r.name.strip(),
            "relation": (r.relation or "").strip() or None,
            "phone": (r.phone or "").strip() or None,
            "address": (r.address or "").strip() or None,
        }
        for r in body.rows
    ]

    response = (
        supabase.table("guests")
        .upsert(payload, on_conflict="wedding_id,name,relation")
        .execute()
    )
    return GuestBulkOut(inserted=len(response.data or []))
