from __future__ import annotations

import re
import uuid
from pathlib import Path

SAFE_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")

SVG_DOWNLOAD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}

TEXT_DOWNLOAD_HEADERS = {
    "X-Content-Type-Options": "nosniff",
}

IMAGE_PREVIEW_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "public, max-age=3600, immutable",
}


class InvalidIdentifierError(ValueError):
    """Raised when an input_id or job_id fails strict format validation."""


def generate_safe_id() -> str:
    return uuid.uuid4().hex


def validate_safe_id(value: str, name: str = "id") -> str:
    if not isinstance(value, str) or not SAFE_ID_RE.fullmatch(value):
        raise InvalidIdentifierError(f"Invalid {name}: must be 16-64 lowercase hex characters.")
    return value


def safe_subpath(base_dir: Path, *parts: str) -> Path:
    """Join parts under base_dir and guarantee the resolved path stays inside base_dir."""
    base_resolved = base_dir.resolve()
    candidate = base_resolved
    for part in parts:
        if not part or "\x00" in part or "/" in part or "\\" in part or part in (".", ".."):
            raise InvalidIdentifierError("Path segment contains forbidden characters.")
        candidate = candidate / part
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise InvalidIdentifierError("Resolved path escapes base directory.")
    return resolved
