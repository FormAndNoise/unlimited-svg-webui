from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from .security import generate_safe_id, safe_subpath

ALLOWED_CONTENT_TYPES = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
})

ALLOWED_PIL_FORMATS = frozenset({"PNG", "JPEG", "WEBP"})


class PreprocessError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class PreprocessedInput:
    input_id: str
    orig_width: int
    orig_height: int
    had_alpha: bool
    exif_transposed: bool
    padded_path: Path
    padded_preview_url: str


def has_alpha_channel(image: Image.Image) -> bool:
    return image.mode in ("RGBA", "LA", "PA") or ("transparency" in image.info)


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Composite transparent pixels onto solid white (255, 255, 255)."""
    if not has_alpha_channel(image):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def preprocess_image_bytes(
    raw_bytes: bytes,
    *,
    content_type: Optional[str],
    inputs_dir: Path,
    max_upload_bytes: int = 25 * 1024 * 1024,
    max_image_pixels: int = 100_000_000,
    pad_size: int = 2048,
    pad_color: tuple[int, int, int] = (127, 127, 127),
) -> PreprocessedInput:
    if not raw_bytes:
        raise PreprocessError(400, "Uploaded image file is empty.")
    if len(raw_bytes) > max_upload_bytes:
        raise PreprocessError(
            413,
            f"Uploaded file exceeds maximum allowed size of {max_upload_bytes // (1024 * 1024)} MiB.",
        )

    normalized_ct = (content_type or "").split(";")[0].strip().lower()
    if normalized_ct and normalized_ct != "application/octet-stream":
        if normalized_ct not in ALLOWED_CONTENT_TYPES:
            raise PreprocessError(
                415,
                f"Unsupported media type '{normalized_ct}'. Allowed: PNG, JPEG, WebP.",
            )

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_image_pixels
    try:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_PIL_FORMATS:
                    raise PreprocessError(
                        415,
                        f"Unsupported image format '{fmt or 'unknown'}'. Allowed: PNG, JPEG, WebP.",
                    )

                exif_orientation = 1
                try:
                    exif = img.getexif()
                    if exif:
                        exif_orientation = int(exif.get(274, 1) or 1)
                except Exception:
                    exif_orientation = 1
                exif_transposed = exif_orientation != 1

                # Force full decode while under MAX_IMAGE_PIXELS protection
                img.load()
                transposed = ImageOps.exif_transpose(img)
                orig_width, orig_height = transposed.size
                if orig_width <= 0 or orig_height <= 0:
                    raise PreprocessError(400, "Invalid image dimensions.")

                had_alpha = has_alpha_channel(transposed)
                rgb = flatten_alpha(transposed)
                padded = ImageOps.pad(
                    rgb,
                    (pad_size, pad_size),
                    method=Image.Resampling.BICUBIC,
                    color=pad_color,
                )
        except PreprocessError:
            raise
        except Image.DecompressionBombError:
            raise PreprocessError(413, "Image exceeds maximum allowed pixel count.")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise PreprocessError(400, f"Invalid or corrupted image file: {exc}")
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

    input_id = generate_safe_id()
    inputs_dir.mkdir(parents=True, exist_ok=True)
    input_folder = safe_subpath(inputs_dir, input_id)
    input_folder.mkdir(parents=True, exist_ok=True)

    padded_path = safe_subpath(input_folder, "padded.png")
    tmp_path = safe_subpath(input_folder, "padded.png.tmp")
    padded.save(tmp_path, format="PNG")
    os.replace(tmp_path, padded_path)

    meta = {
        "input_id": input_id,
        "orig_width": orig_width,
        "orig_height": orig_height,
        "had_alpha": had_alpha,
        "exif_transposed": exif_transposed,
        "pad_size": pad_size,
        "pad_color": list(pad_color),
    }
    meta_path = safe_subpath(input_folder, "meta.json")
    meta_tmp = safe_subpath(input_folder, "meta.json.tmp")
    meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(meta_tmp, meta_path)

    return PreprocessedInput(
        input_id=input_id,
        orig_width=orig_width,
        orig_height=orig_height,
        had_alpha=had_alpha,
        exif_transposed=exif_transposed,
        padded_path=padded_path,
        padded_preview_url=f"/api/inputs/{input_id}/padded.png",
    )
