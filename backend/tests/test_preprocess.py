from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from PIL import Image

from backend.app import create_app
from backend.config import Settings
from backend.vram import VramSnapshot


def _make_settings(tmp_path: Path, max_upload_bytes: int = 25 * 1024 * 1024) -> Settings:
    return Settings(
        workspace_root=tmp_path,
        data_dir=tmp_path / "data",
        vllm_venv=tmp_path / ".venv-svg-vllm",
        hf_venv=tmp_path / ".venv-svg-hf",
        hf_worker_script=tmp_path / "hf_worker.py",
        max_upload_bytes=max_upload_bytes,
    )


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_preprocess_rgba_alpha_to_white_and_2048_gray_pad(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path), vram_probe=lambda: VramSnapshot(500, 12288))
    # Wide 400x200 RGBA image: left half transparent, right half solid red
    img = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    for x in range(200, 400):
        for y in range(200):
            img.putpixel((x, y), (255, 0, 0, 255))

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        resp = await client.post(
            "/api/preprocess",
            files={"file": ("transparent.png", _png_bytes(img), "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["orig_width"] == 400
        assert body["orig_height"] == 200
        assert body["had_alpha"] is True
        assert body["exif_transposed"] is False
        assert body["padded_preview_url"] == f"/api/inputs/{body['input_id']}/padded.png"

        # Fetch the padded preview and inspect exact dimensions & pixel values
        prev = await client.get(body["padded_preview_url"])
        assert prev.status_code == 200
        assert prev.headers["content-type"] == "image/png"
        assert prev.headers["x-content-type-options"] == "nosniff"

        padded = Image.open(io.BytesIO(prev.content))
        assert padded.size == (2048, 2048)
        assert padded.mode == "RGB"
        # Top letterbox bar must be exact gray (127, 127, 127)
        assert padded.getpixel((1024, 50)) == (127, 127, 127)
        assert padded.getpixel((1024, 2000)) == (127, 127, 127)
        # Left interior (previously transparent) must be flattened to pure white (255, 255, 255)
        assert padded.getpixel((200, 1024)) == (255, 255, 255)
        # Right interior must remain red
        r, g, b = padded.getpixel((1800, 1024))
        assert r > 240 and g < 15 and b < 15


@pytest.mark.asyncio
async def test_preprocess_exif_orientation_transpose(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path), vram_probe=lambda: VramSnapshot(0, 12288))
    # 300x100 JPEG tagged with EXIF Orientation=6 (90 deg CW -> transposed should be 100x300)
    img = Image.new("RGB", (300, 100), (20, 120, 220))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        resp = await client.post(
            "/api/preprocess",
            files={"file": ("rotated.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["exif_transposed"] is True
        assert body["had_alpha"] is False
        assert body["orig_width"] == 100
        assert body["orig_height"] == 300


@pytest.mark.asyncio
async def test_preprocess_webp_and_validation_errors(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, max_upload_bytes=16 * 1024), vram_probe=lambda: VramSnapshot(0, 12288))
    img = Image.new("RGB", (64, 64), (10, 200, 50))
    webp_buf = io.BytesIO()
    img.save(webp_buf, format="WEBP")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # Valid WebP
        ok = await client.post(
            "/api/preprocess",
            files={"file": ("sample.webp", webp_buf.getvalue(), "image/webp")},
        )
        assert ok.status_code == 200
        assert ok.json()["orig_width"] == 64

        # Unsupported MIME type (SVG upload rejected)
        bad_mime = await client.post(
            "/api/preprocess",
            files={"file": ("attack.svg", b"<svg></svg>", "image/svg+xml")},
        )
        assert bad_mime.status_code == 415

        # Spoofed MIME with non-image bytes
        corrupt = await client.post(
            "/api/preprocess",
            files={"file": ("fake.png", b"not really a png file", "image/png")},
        )
        assert corrupt.status_code == 400

        # Oversized upload (> 16 KiB limit in test settings)
        too_big = await client.post(
            "/api/preprocess",
            files={"file": ("big.png", b"\x89PNG" + b"\x00" * (20 * 1024), "image/png")},
        )
        assert too_big.status_code == 413

        # Empty file
        empty = await client.post(
            "/api/preprocess",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert empty.status_code == 400