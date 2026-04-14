import json
import logging
import re
from typing import Any

from ollama import Client as OllamaClient
from supabase import Client as SupabaseClient

from app.services.storage import StorageUrlError, download_media
from app.worker.prompts import IMAGE_PROMPT

logger = logging.getLogger(__name__)


SUPPORTED_IMAGE_TYPES = {"CASH", "ENVELOPE"}


class ExtractionError(RuntimeError):
    pass


_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _strip_code_fence(content: str) -> str:
    """Strip a leading/trailing markdown code fence if present."""
    match = _FENCE_RE.match(content)
    if match:
        return match.group(1).strip()
    return content.strip()


def _extract_name_from_image(
    client: OllamaClient,
    model: str,
    image_bytes: bytes,
) -> str:
    response = client.chat(
        model=model,
        format="json",
        options={"temperature": 0},
        messages=[
            {
                "role": "user",
                "content": IMAGE_PROMPT,
                "images": [image_bytes],
            }
        ],
    )

    content = response.get("message", {}).get("content", "")
    if not content:
        raise ExtractionError("Ollama returned empty content")

    cleaned = _strip_code_fence(content)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ExtractionError(
            f"Ollama returned non-JSON content: {content!r}"
        ) from exc

    name = parsed.get("name")
    if not isinstance(name, str):
        raise ExtractionError(f"Ollama JSON missing string 'name' field: {parsed!r}")

    return name.strip()


def extract_row(
    row: dict[str, Any],
    supabase: SupabaseClient,
    ollama: OllamaClient,
    model: str,
) -> str:
    """Download media for a row and return the extracted guest name.

    Raises ExtractionError on any failure.
    """
    entry_type = row.get("entry_type")
    media_url = row.get("media_url")

    if entry_type not in SUPPORTED_IMAGE_TYPES:
        raise ExtractionError(f"Unsupported entry_type for v1: {entry_type!r}")
    if not media_url:
        raise ExtractionError("Row has no media_url")

    try:
        image_bytes = download_media(supabase, media_url)
    except StorageUrlError as exc:
        raise ExtractionError(f"Bad media_url: {exc}") from exc
    except Exception as exc:
        raise ExtractionError(f"Failed to download media: {exc}") from exc

    if not image_bytes:
        raise ExtractionError("Downloaded media is empty")

    try:
        name = _extract_name_from_image(ollama, model, image_bytes)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Unexpected error calling Ollama: {exc}") from exc

    if not name:
        raise ExtractionError("Model returned empty name")

    return name
