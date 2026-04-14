import logging
import threading
from typing import Any

from ollama import Client as OllamaClient
from supabase import Client as SupabaseClient

from app.config import Settings
from app.services.matching import match_guest
from app.worker.extractor import ExtractionError, extract_row

logger = logging.getLogger(__name__)


class ShutdownFlag:
    def __init__(self) -> None:
        self._event = threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float) -> None:
        self._event.wait(timeout)


def _claim_one(supabase: SupabaseClient) -> dict[str, Any] | None:
    response = supabase.rpc("claim_pending_ledger").execute()
    rows = response.data or []
    if not rows:
        return None
    return rows[0]


def _fetch_guests(
    supabase: SupabaseClient,
    wedding_id: str | None,
) -> list[dict[str, Any]]:
    """Fetch guest candidates for auto-matching.

    Scoped by wedding_id so we never match across weddings. If the claimed
    row has no wedding_id (legacy/migration case), return an empty list to
    skip matching rather than risk a cross-wedding match.
    """
    if not wedding_id:
        return []
    response = (
        supabase.table("guests")
        .select("id,name")
        .eq("wedding_id", wedding_id)
        .execute()
    )
    return response.data or []


def _mark_completed(
    supabase: SupabaseClient,
    row_id: str,
    extracted_name: str,
    guest_id: str | None,
) -> None:
    payload: dict[str, Any] = {
        "extracted_name": extracted_name,
        "status": "COMPLETED",
    }
    if guest_id is not None:
        payload["guest_id"] = guest_id
    supabase.table("ledger").update(payload).eq("id", row_id).execute()


def _mark_failed(supabase: SupabaseClient, row_id: str) -> None:
    supabase.table("ledger").update({"status": "FAILED"}).eq("id", row_id).execute()


def process_next(
    supabase: SupabaseClient,
    ollama: OllamaClient,
    settings: Settings,
) -> bool:
    """Claim and process at most one pending row.

    Returns True if a row was processed (success or failure), False if the
    queue was empty.
    """
    row = _claim_one(supabase)
    if row is None:
        return False

    row_id = row["id"]
    entry_type = row.get("entry_type")
    logger.info("Claimed row %s (entry_type=%s)", row_id, entry_type)

    try:
        name = extract_row(row, supabase, ollama, settings.ollama_model)
    except ExtractionError as exc:
        logger.warning("Extraction failed for row %s: %s", row_id, exc)
        _mark_failed(supabase, row_id)
        return True
    except Exception:
        logger.exception("Unexpected error processing row %s", row_id)
        _mark_failed(supabase, row_id)
        return True

    guest_id: str | None = None
    try:
        guests = _fetch_guests(supabase, row.get("wedding_id"))
        guest_id = match_guest(name, guests, settings.guest_match_threshold)
    except Exception:
        logger.exception("Guest match lookup failed for row %s; continuing", row_id)

    try:
        _mark_completed(supabase, row_id, name, guest_id)
    except Exception:
        logger.exception("Failed to mark row %s COMPLETED", row_id)
        _mark_failed(supabase, row_id)
        return True

    logger.info(
        "Completed row %s: extracted_name=%r guest_id=%s",
        row_id,
        name,
        guest_id,
    )
    return True


def run_forever(
    settings: Settings,
    supabase: SupabaseClient,
    ollama: OllamaClient,
    shutdown: ShutdownFlag,
) -> None:
    logger.info(
        "Poller started (model=%s, interval=%.1fs, match_threshold=%d)",
        settings.ollama_model,
        settings.poll_interval_seconds,
        settings.guest_match_threshold,
    )
    while not shutdown.is_set():
        try:
            processed = process_next(supabase, ollama, settings)
        except Exception:
            logger.exception("Poller tick failed; continuing")
            processed = False

        if shutdown.is_set():
            break

        if not processed:
            shutdown.wait(settings.poll_interval_seconds)
        else:
            shutdown.wait(min(settings.poll_interval_seconds, 1.0))

    logger.info("Poller shutting down")
