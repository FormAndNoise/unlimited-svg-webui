from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.app import create_app
from backend.backends import BackendPreflightError, assert_deepseek_ocr_2048_patch, assert_vllm_preflight
from backend.config import Settings
from backend.security import InvalidIdentifierError, safe_subpath, validate_safe_id
from backend.vram import VramSnapshot


def test_validate_safe_id_rejects_traversal_and_junk() -> None:
    bad_ids = [
        "",
        "short",
        "../etc/passwd",
        "..\\windows\\system32",
        "a" * 16 + "/../b",
        "a" * 15,
        "A" * 32,  # uppercase rejected
        "g" * 32,  # non-hex rejected
        "a" * 32 + "\x00",
        "0123456789abcdef..0123456789abcdef",
    ]
    for bad in bad_ids:
        with pytest.raises(InvalidIdentifierError):
            validate_safe_id(bad)

    good = "0123456789abcdef0123456789abcdef"
    assert validate_safe_id(good) == good


def test_safe_subpath_blocks_escape(tmp_path: Path) -> None:
    base = tmp_path / "jobs"
    base.mkdir()
    ok = safe_subpath(base, "0123456789abcdef", "output.txt")
    assert ok.is_relative_to(base.resolve())

    for bad in ("..", "../secret", "a/b", "a\\b", "foo\x00bar", "."):
        with pytest.raises(InvalidIdentifierError):
            safe_subpath(base, bad)


@pytest.mark.asyncio
async def test_api_endpoints_reject_path_traversal_ids(tmp_path: Path) -> None:
    settings = Settings(
        workspace_root=tmp_path,
        data_dir=tmp_path / "data",
        vllm_venv=tmp_path / ".venv-svg-vllm",
        hf_venv=tmp_path / ".venv-svg-hf",
        hf_worker_script=tmp_path / "hf_worker.py",
    )
    app = create_app(settings, vram_probe=lambda: VramSnapshot(0, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # POST /api/jobs with traversal input_id
        r1 = await client.post("/api/jobs", json={"input_id": "../../etc/passwd"})
        assert r1.status_code == 400

        # Encoded traversal on preview, stream, cancel, artifacts
        r2 = await client.get("/api/inputs/..%2F..%2Fetc%2Fpasswd/padded.png")
        assert r2.status_code in (400, 404)

        r3 = await client.get("/api/jobs/not-a-valid-id/stream?offset=0")
        assert r3.status_code == 400

        r4 = await client.post("/api/jobs/not-a-valid-id/cancel")
        assert r4.status_code == 400

        r5 = await client.get("/api/jobs/not-a-valid-id/artifacts/svg")
        assert r5.status_code == 400

        r6 = await client.get("/api/jobs/0123456789abcdef0123456789abcdef/artifacts/exe")
        assert r6.status_code == 422


def test_vllm_2048_patch_assertion(tmp_path: Path) -> None:
    # Unpatched file must fail preflight
    unpatched = tmp_path / "deepseek_ocr.py"
    unpatched.write_text("BASE_SIZE = 1024\nIMAGE_SIZE = 640\nCROP_MODE = True\n", encoding="utf-8")
    with pytest.raises(BackendPreflightError) as exc_info:
        assert_deepseek_ocr_2048_patch(unpatched)
    assert "BASE_SIZE = 2048" in str(exc_info.value)

    # Patched file passes
    patched = tmp_path / "deepseek_ocr_ok.py"
    patched.write_text("BASE_SIZE = 2048\nIMAGE_SIZE = 2048\nCROP_MODE = False\n", encoding="utf-8")
    assert_deepseek_ocr_2048_patch(patched)


def test_real_workspace_vllm_preflight_passes() -> None:
    # Verifies gcc + .venv-svg-vllm + deepseek_ocr.py 2048 patch on a machine with the vLLM worker installed
    real_settings = Settings.from_env()
    if not real_settings.vllm_venv.exists():
        pytest.skip("Local .venv-svg-vllm worker not installed in CPU-only environment")
    assert_vllm_preflight(real_settings)
