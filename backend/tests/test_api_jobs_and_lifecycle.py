from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
import pytest
from PIL import Image

from backend.app import create_app
from backend.backends import StreamDelta
from backend.config import Settings
from backend.schemas import BackendType, GenerationParams
from backend.vram import VramSnapshot


class FakeRunner:
    def __init__(
        self,
        name: BackendType,
        chunks: list[str],
        *,
        delay_s: float = 0.0,
        lifecycle_log: Optional[list[str]] = None,
        finish_reason: str = "stop",
    ) -> None:
        self.name: BackendType = name
        self.chunks = chunks
        self.delay_s = delay_s
        self.lifecycle_log = lifecycle_log if lifecycle_log is not None else []
        self.finish_reason = finish_reason
        self._running = False
        self.last_params: Optional[GenerationParams] = None

    @property
    def is_running(self) -> bool:
        return self._running

    async def is_healthy(self) -> bool:
        return self._running

    async def start(self) -> None:
        self.lifecycle_log.append(f"start:{self.name}")
        self._running = True

    async def stop(self) -> None:
        self.lifecycle_log.append(f"stop:{self.name}")
        self._running = False

    async def stream_generate(
        self,
        image_path: Path,
        params: GenerationParams,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamDelta]:
        self.last_params = params
        total = 0
        for piece in self.chunks:
            if cancel_event.is_set():
                yield StreamDelta(finish_reason="cancelled")
                return
            if self.delay_s > 0:
                try:
                    await asyncio.wait_for(cancel_event.wait(), timeout=self.delay_s)
                    yield StreamDelta(finish_reason="cancelled")
                    return
                except asyncio.TimeoutError:
                    pass
            total += 2
            yield StreamDelta(text=piece, token_delta=2, total_tokens=total)
        yield StreamDelta(total_tokens=total, finish_reason=self.finish_reason)


def _parse_sse(raw: str) -> list[tuple[str, dict, Optional[str]]]:
    events: list[tuple[str, dict, Optional[str]]] = []
    for block in raw.strip().split("\n\n"):
        if not block.strip() or block.strip().startswith(":"):
            continue
        ev_type = "message"
        ev_id = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_type = line[6:].strip()
            elif line.startswith("id:"):
                ev_id = line[3:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_type, json.loads("\n".join(data_lines)), ev_id))
    return events


async def _upload_sample(client: httpx.AsyncClient) -> str:
    img = Image.new("RGB", (128, 128), (100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    resp = await client.post(
        "/api/preprocess",
        files={"file": ("sample.png", buf.getvalue(), "image/png")},
    )
    assert resp.status_code == 200
    return resp.json()["input_id"]


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        workspace_root=tmp_path,
        data_dir=tmp_path / "data",
        vllm_venv=tmp_path / ".venv-svg-vllm",
        hf_venv=tmp_path / ".venv-svg-hf",
        hf_worker_script=tmp_path / "hf_worker.py",
    )


@pytest.mark.asyncio
async def test_health_and_backend_switch_mutual_exclusion(tmp_path: Path) -> None:
    log: list[str] = []
    runners = {
        "vllm": FakeRunner("vllm", ["<svg></svg>"], lifecycle_log=log),
        "hf": FakeRunner("hf", ["<svg></svg>"], lifecycle_log=log),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(1024, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        h0 = await client.get("/api/health")
        assert h0.status_code == 200
        j0 = h0.json()
        assert j0["backend"] == "vllm"
        assert j0["status"] == "ready"
        assert j0["active_job_id"] is None
        assert j0["vram_used_mib"] == 1024
        assert j0["vram_total_mib"] == 12288

        # Switch to vllm (starts vllm)
        s1 = await client.post("/api/backend/switch", json={"backend": "vllm"})
        assert s1.status_code == 200
        assert s1.json()["backend"] == "vllm"
        assert s1.json()["model_loaded"] is True
        assert runners["vllm"].is_running is True
        assert runners["hf"].is_running is False

        # Switch to hf (must stop vllm BEFORE starting hf!)
        s2 = await client.post("/api/backend/switch", json={"backend": "hf"})
        assert s2.status_code == 200
        assert s2.json()["backend"] == "hf"
        assert runners["vllm"].is_running is False
        assert runners["hf"].is_running is True
        assert log == ["start:vllm", "stop:vllm", "start:hf"]


@pytest.mark.asyncio
async def test_job_sse_stream_reconnect_and_artifacts(tmp_path: Path) -> None:
    svg_chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">',
        '<rect x="10" y="10" width="80" height="80" fill="#3B82F6"/>',
        '<circle cx="50" cy="50" r="20" fill="#FFFFFF"/>',
        "</svg>",
    ]
    runners = {
        "vllm": FakeRunner("vllm", svg_chunks),
        "hf": FakeRunner("hf", svg_chunks),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(4000, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        input_id = await _upload_sample(client)

        create_resp = await client.post(
            "/api/jobs",
            json={
                "input_id": input_id,
                "backend": "vllm",
                "params": {
                    "do_sample": False,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 0,
                    "repetition_penalty": 1.0,
                    "max_new_tokens": 4096,
                },
            },
        )
        assert create_resp.status_code == 200
        job_id = create_resp.json()["job_id"]

        # Stream full job from offset=0
        sse_resp = await client.get(f"/api/jobs/{job_id}/stream?offset=0")
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]

        events = _parse_sse(sse_resp.text)
        chunk_events = [e for e in events if e[0] == "chunk"]
        done_events = [e for e in events if e[0] == "done"]
        assert len(chunk_events) == 4
        assert len(done_events) == 1

        # Verify telemetry fields on chunk events
        for idx, (_, data, ev_id) in enumerate(chunk_events):
            assert ev_id == str(idx)
            assert data["offset"] == idx
            assert data["text"] == svg_chunks[idx]
            assert data["token_count"] == (idx + 1) * 2
            assert isinstance(data["tokens_per_sec"], (int, float))
            assert isinstance(data["elapsed_ms"], int)
            assert data["loop_suspected"] is False

        done_data = done_events[0][1]
        assert done_data["finish_reason"] == "stop"
        assert done_data["valid_xml"] is True
        assert done_data["parse_error"] is None
        assert done_data["svg_text"] == "".join(svg_chunks)
        assert done_data["svg_url"] == f"/api/jobs/{job_id}/artifacts/svg"
        assert done_data["txt_url"] == f"/api/jobs/{job_id}/artifacts/txt"

        # Simulate browser refresh / server memory eviction and reconnect from offset=2
        app.state.job_manager._jobs.clear()
        reconnect = await client.get(f"/api/jobs/{job_id}/stream?offset=2")
        assert reconnect.status_code == 200
        rec_events = _parse_sse(reconnect.text)
        rec_chunks = [e for e in rec_events if e[0] == "chunk"]
        assert [c[1]["offset"] for c in rec_chunks] == [2, 3]
        assert [c[1]["text"] for c in rec_chunks] == svg_chunks[2:]
        assert any(e[0] == "done" and e[1]["valid_xml"] is True for e in rec_events)

        # Also test Last-Event-ID header reconnect
        reconnect_hdr = await client.get(f"/api/jobs/{job_id}/stream", headers={"Last-Event-ID": "2"})
        hdr_chunks = [e for e in _parse_sse(reconnect_hdr.text) if e[0] == "chunk"]
        assert [c[1]["offset"] for c in hdr_chunks] == [3]

        # Download SVG & TXT artifacts and verify security headers
        svg_dl = await client.get(f"/api/jobs/{job_id}/artifacts/svg")
        assert svg_dl.status_code == 200
        assert svg_dl.text == "".join(svg_chunks)
        assert svg_dl.headers["x-content-type-options"] == "nosniff"
        assert "sandbox" in svg_dl.headers["content-security-policy"]
        assert "attachment" in svg_dl.headers["content-disposition"]

        txt_dl = await client.get(f"/api/jobs/{job_id}/artifacts/txt")
        assert txt_dl.status_code == 200
        assert txt_dl.text == "".join(svg_chunks)
        assert txt_dl.headers["x-content-type-options"] == "nosniff"


@pytest.mark.asyncio
async def test_active_job_blocks_switch_and_cancel_preserves_partial_output(tmp_path: Path) -> None:
    slow_chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg">\n',
        '  <rect x="0" y="0" width="10" height="10"/>\n',
        '  <path d="M0 0 L10 10"/>\n',
        '  <circle cx="5" cy="5" r="2"/>\n',
        "</svg>",
    ]
    runners = {
        "vllm": FakeRunner("vllm", slow_chunks, delay_s=0.12),
        "hf": FakeRunner("hf", slow_chunks, delay_s=0.05),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(8000, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        input_id = await _upload_sample(client)

        create_resp = await client.post("/api/jobs", json={"input_id": input_id, "backend": "vllm"})
        assert create_resp.status_code == 200
        job_id = create_resp.json()["job_id"]

        # Wait briefly so 1-2 chunks are emitted while job is still active
        await asyncio.sleep(0.18)

        # Switching backend while job is active MUST fail with 409
        sw = await client.post("/api/backend/switch", json={"backend": "hf"})
        assert sw.status_code == 409

        # Starting a second concurrent job MUST fail with 409
        j2 = await client.post("/api/jobs", json={"input_id": input_id, "backend": "vllm"})
        assert j2.status_code == 409

        # Health must report busy and active_job_id
        health_busy = await client.get("/api/health")
        assert health_busy.json()["status"] == "busy"
        assert health_busy.json()["active_job_id"] == job_id

        # Cancel the job cleanly
        cancel_resp = await client.post(f"/api/jobs/{job_id}/cancel")
        assert cancel_resp.status_code == 200

        # Stream should terminate with done(finish_reason="cancelled") and partial tokens + parse_error
        sse_resp = await client.get(f"/api/jobs/{job_id}/stream?offset=0")
        events = _parse_sse(sse_resp.text)
        done_events = [e for e in events if e[0] == "done"]
        assert len(done_events) == 1
        done_data = done_events[0][1]
        assert done_data["finish_reason"] == "cancelled"
        assert done_data["valid_xml"] is False
        assert done_data["parse_error"] is not None
        assert done_data["parse_error"]["line"] >= 1
        assert done_data["parse_error"]["col"] >= 1
        assert done_data["svg_url"] is None

        # Partial output.txt must be preserved; invalid svg artifact returns 404
        txt_resp = await client.get(f"/api/jobs/{job_id}/artifacts/txt")
        assert txt_resp.status_code == 200
        assert "<svg " in txt_resp.text

        svg_resp = await client.get(f"/api/jobs/{job_id}/artifacts/svg")
        assert svg_resp.status_code == 404

        # GPU slot must now be free -> backend switch to hf succeeds
        sw_after = await client.post("/api/backend/switch", json={"backend": "hf"})
        assert sw_after.status_code == 200
        assert sw_after.json()["backend"] == "hf"
        assert sw_after.json()["status"] == "ready"


@pytest.mark.asyncio
async def test_loop_suspected_flag_and_param_validation(tmp_path: Path) -> None:
    loop_unit = '<path d="M10 20 L30 40 L50 60 Z" fill="#abcdef"/>'
    loop_chunks = ['<svg xmlns="http://www.w3.org/2000/svg">'] + [loop_unit] * 6 + ["</svg>"]
    runners = {
        "vllm": FakeRunner("vllm", loop_chunks),
        "hf": FakeRunner("hf", loop_chunks),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(0, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        input_id = await _upload_sample(client)

        # Invalid params rejected with 422
        bad = await client.post(
            "/api/jobs",
            json={"input_id": input_id, "params": {"max_new_tokens": 50000}},
        )
        assert bad.status_code == 422

        # Degenerate looping stream flips loop_suspected=True
        ok = await client.post("/api/jobs", json={"input_id": input_id, "backend": "vllm"})
        job_id = ok.json()["job_id"]
        sse = await client.get(f"/api/jobs/{job_id}/stream?offset=0")
        chunks = [e[1] for e in _parse_sse(sse.text) if e[0] == "chunk"]
        assert any(c["loop_suspected"] is True for c in chunks)


class FailingStartRunner(FakeRunner):
    async def start(self) -> None:
        self.lifecycle_log.append(f"fail_start:{self.name}")
        raise RuntimeError("Simulated CUDA startup failure")


class FailingMidStreamRunner(FakeRunner):
    async def stream_generate(
        self,
        image_path: Path,
        params: GenerationParams,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamDelta]:
        yield StreamDelta(text='<svg xmlns="http://www.w3.org/2000/svg">', token_delta=3, total_tokens=3)
        raise RuntimeError("CUDA Out of Memory during decode")


@pytest.mark.asyncio
async def test_live_mid_stream_reconnect_from_offset(tmp_path: Path) -> None:
    chunks = [
        '<svg xmlns="http://www.w3.org/2000/svg">',
        '<rect x="1" y="1" width="10" height="10"/>',
        '<circle cx="5" cy="5" r="3"/>',
        "</svg>",
    ]
    runners = {
        "vllm": FakeRunner("vllm", chunks, delay_s=0.05),
        "hf": FakeRunner("hf", chunks, delay_s=0.05),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(0, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        input_id = await _upload_sample(client)
        job_id = (await client.post("/api/jobs", json={"input_id": input_id, "backend": "vllm"})).json()["job_id"]

        # Read only the first 2 chunk events then disconnect mid-stream
        first_part: list[dict] = []
        async with client.stream("GET", f"/api/jobs/{job_id}/stream?offset=0") as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    payload = json.loads(line[5:].strip())
                    if "offset" in payload:
                        first_part.append(payload)
                        if len(first_part) == 2:
                            break
        assert [c["offset"] for c in first_part] == [0, 1]

        # Reconnect live from offset=2 and collect remaining chunks + done
        rest_resp = await client.get(f"/api/jobs/{job_id}/stream?offset=2")
        rest_events = _parse_sse(rest_resp.text)
        rest_chunks = [e[1] for e in rest_events if e[0] == "chunk"]
        assert [c["offset"] for c in rest_chunks] == [2, 3]
        assert any(e[0] == "done" and e[1]["valid_xml"] is True for e in rest_events)


@pytest.mark.asyncio
async def test_switch_failure_reports_error_and_midstream_error_releases_gpu(tmp_path: Path) -> None:
    log: list[str] = []
    runners = {
        "vllm": FailingMidStreamRunner("vllm", [], lifecycle_log=log),
        "hf": FailingStartRunner("hf", [], lifecycle_log=log),
    }
    app = create_app(_make_settings(tmp_path), runners=runners, vram_probe=lambda: VramSnapshot(0, 12288))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        # 1. Switch failure -> 503 and health status == "error"
        sw = await client.post("/api/backend/switch", json={"backend": "hf"})
        assert sw.status_code == 503
        h_err = await client.get("/api/health")
        assert h_err.json()["status"] == "error"
        assert "Simulated CUDA startup failure" in (h_err.json()["error_detail"] or "")

        # 2. Switch back to vllm succeeds and recovers status to "ready"
        sw_ok = await client.post("/api/backend/switch", json={"backend": "vllm"})
        assert sw_ok.status_code == 200
        assert sw_ok.json()["status"] == "ready"

        # 3. Mid-stream decode error emits SSE 'error', preserves partial txt, and frees active_job_id
        input_id = await _upload_sample(client)
        job_id = (await client.post("/api/jobs", json={"input_id": input_id, "backend": "vllm"})).json()["job_id"]
        sse = await client.get(f"/api/jobs/{job_id}/stream?offset=0")
        events = _parse_sse(sse.text)
        err_events = [e for e in events if e[0] == "error"]
        assert len(err_events) == 1
        assert "CUDA Out of Memory" in err_events[0][1]["message"]

        # Partial output.txt preserved
        txt = await client.get(f"/api/jobs/{job_id}/artifacts/txt")
        assert txt.status_code == 200
        assert "<svg " in txt.text

        # GPU slot released
        h_after = await client.get("/api/health")
        assert h_after.json()["active_job_id"] is None
