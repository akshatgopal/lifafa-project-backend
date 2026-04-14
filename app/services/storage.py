import uuid
from urllib.parse import unquote, urlparse

from supabase import Client


class StorageUrlError(ValueError):
    pass


def parse_storage_url(media_url: str) -> tuple[str, str]:
    """Parse a Supabase storage URL into (bucket, object_path).

    Accepts public, authenticated, and signed variants.
    """
    parsed = urlparse(media_url)
    if not parsed.scheme or not parsed.netloc:
        raise StorageUrlError(f"Not a valid URL: {media_url!r}")

    path = parsed.path
    marker = "/storage/v1/object/"
    idx = path.find(marker)
    if idx == -1:
        raise StorageUrlError(f"Not a Supabase storage URL: {media_url!r}")

    after = path[idx + len(marker):]  # e.g. "public/media/snap_123.jpg"
    parts = after.split("/", 2)
    if len(parts) < 3:
        raise StorageUrlError(f"Malformed Supabase storage URL: {media_url!r}")

    _access_kind, bucket, object_path = parts
    return bucket, unquote(object_path)


def download_media(client: Client, media_url: str) -> bytes:
    bucket, object_path = parse_storage_url(media_url)
    return client.storage.from_(bucket).download(object_path)


def upload_to_media_bucket(
    client: Client,
    bucket: str,
    file_bytes: bytes,
    *,
    prefix: str,
    extension: str,
    content_type: str | None = None,
) -> str:
    """Upload bytes to the storage bucket and return the public URL."""
    ext = extension.lstrip(".") or "bin"
    filename = f"{prefix}_{uuid.uuid4().hex}.{ext}"

    file_options: dict[str, str] = {}
    if content_type:
        file_options["content-type"] = content_type

    client.storage.from_(bucket).upload(
        path=filename,
        file=file_bytes,
        file_options=file_options or None,
    )

    return client.storage.from_(bucket).get_public_url(filename)
