from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Optional, Protocol

import httpx

from .config import Settings
from .schemas import BackendType, GenerationParams, HealthStatus
from .vram import VramProbeFn, query_nvidia_smi_vram


class BackendError(RuntimeError):
    """Base error for backend lifecycle or inference failures."""


class BackendPreflightError(BackendError):
    """Raised when required environment assertions (gcc, 2048 patch, venv) fail."""


class BackendBusyError(BackendError):
    """Raised when a switch or second job is attempted while a job is active."""


@dataclass
class StreamDelta:
    text: str = ""
    token_delta: int = 0
    total_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


class BackendRunner(Protocol):
    name: BackendType

    @property
    def is_running(self) -> bool: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def is_healthy(self) -> bool: ...

    def stream_generate(
        self,
        image_path: Path,
        params: GenerationParams,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamDelta]: ...


def find_vllm_deepseek_ocr_processor(vllm_venv: Path) -> Optional[Path]:
    matches = sorted(
        vllm_venv.glob("lib/python*/site-packages/vllm/transformers_utils/processors/deepseek_ocr.py")
    )
    return matches[0] if matches else None


def assert_deepseek_ocr_2048_patch(processor_path: Path) -> None:
    """Verify deepseek_ocr.py carries the Phase 1 2048x2048 non-cropped patch."""
    if not processor_path.is_file():
        raise BackendPreflightError(f"vLLM processor file not found: {processor_path}")
    content = processor_path.read_text(encoding="utf-8")
    checks = [
        ("BASE_SIZE = 2048", re.compile(r"^\s*BASE_SIZE\s*=\s*2048\b", re.MULTILINE)),
        ("IMAGE_SIZE = 2048", re.compile(r"^\s*IMAGE_SIZE\s*=\s*2048\b", re.MULTILINE)),
        ("CROP_MODE = False", re.compile(r"^\s*CROP_MODE\s*=\s*False\b", re.MULTILINE)),
    ]
    missing = [label for label, rx in checks if not rx.search(content)]
    if missing:
        raise BackendPreflightError(
            f"vLLM deepseek_ocr.py is missing required 2048 patch settings ({', '.join(missing)}) at {processor_path}."
        )


def assert_vllm_preflight(settings: Settings) -> None:
    if shutil.which("gcc") is None:
        raise BackendPreflightError("gcc not found on PATH; required for Triton JIT in vLLM.")
    vllm_bin = settings.vllm_venv / "bin" / "vllm"
    if not vllm_bin.is_file():
        raise BackendPreflightError(f"vLLM executable not found at {vllm_bin}.")
    proc_path = find_vllm_deepseek_ocr_processor(settings.vllm_venv)
    if proc_path is None:
        raise BackendPreflightError(
            f"Could not locate vllm/transformers_utils/processors/deepseek_ocr.py in {settings.vllm_venv}."
        )
    assert_deepseek_ocr_2048_patch(proc_path)


def _find_vllm_cudnn_lib(vllm_venv: Path) -> Optional[Path]:
    matches = sorted(vllm_venv.glob("lib/python*/site-packages/nvidia/cudnn/lib"))
    return matches[0] if matches else None


async def _terminate_process_group(proc: subprocess.Popen[bytes], grace_s: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass

    loop = asyncio.get_running_loop()
    deadline = loop.time() + grace_s
    while loop.time() < deadline:
        if proc.poll() is not None:
            return
        await asyncio.sleep(0.2)

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass

    for _ in range(25):
        if proc.poll() is not None:
            return
        await asyncio.sleep(0.1)


def _tail_file(path: Path, lines: int = 25) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception:
        return ""


class VllmRunner:
    name: BackendType = "vllm"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._log_file = None
        self._log_path = settings.data_dir / "logs" / "vllm.log"

    @property
    def base_url(self) -> str:
        return f"http://{self._settings.vllm_host}:{self._settings.vllm_port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    async def is_healthy(self) -> bool:
        if not self.is_running:
            return False
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/v1/models")
                return r.status_code == 200
        except Exception:
            return False

    async def start(self) -> None:
        if self.is_running and await self.is_healthy():
            return
        await self.stop()
        assert_vllm_preflight(self._settings)

        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log_path.open("wb")

        env = os.environ.copy()
        cudnn_lib = _find_vllm_cudnn_lib(self._settings.vllm_venv)
        if cudnn_lib and cudnn_lib.is_dir():
            prev_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{cudnn_lib}:{prev_ld}" if prev_ld else str(cudnn_lib)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["VLLM_USE_V2_MODEL_RUNNER"] = "0"
        env["TRITON_ALLOW_NON_CONSTEXPR_GLOBALS"] = "1"
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"

        vllm_bin = str(self._settings.vllm_venv / "bin" / "vllm")
        cmd = [
            vllm_bin,
            "serve",
            self._settings.model_name,
            "--served-model-name",
            self._settings.served_model_name,
            "--trust-remote-code",
            "--no-enable-prefix-caching",
            "--mm-processor-cache-gb",
            "0",
            "--limit-mm-per-prompt",
            '{"image":1}',
            "--max-model-len",
            str(self._settings.vllm_max_model_len),
            "--max-num-seqs",
            "1",
            "--gpu-memory-utilization",
            str(self._settings.vllm_gpu_memory_utilization),
            "--compilation-config",
            '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}',
            "--host",
            self._settings.vllm_host,
            "--port",
            str(self._settings.vllm_port),
        ]

        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.startup_timeout_s
        while loop.time() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                tail = _tail_file(self._log_path)
                await self.stop()
                raise BackendError(f"vLLM exited early (rc={rc}). Log tail:\n{tail}")
            if await self.is_healthy():
                return
            await asyncio.sleep(1.0)

        tail = _tail_file(self._log_path)
        await self.stop()
        raise BackendError(f"Timed out waiting for vLLM readiness after {self._settings.startup_timeout_s}s.\n{tail}")

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            await _terminate_process_group(proc, grace_s=10.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    async def stream_generate(
        self,
        image_path: Path,
        params: GenerationParams,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamDelta]:
        png_bytes = await asyncio.to_thread(image_path.read_bytes)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        if params.do_sample and params.temperature > 0.0:
            temperature = params.temperature
            top_p = params.top_p
            top_k = params.top_k
        else:
            temperature = 0.0
            top_p = 1.0
            top_k = 0

        payload = {
            "model": self._settings.served_model_name,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": "<image> SVG:"},
                    ],
                }
            ],
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": params.repetition_penalty,
            "max_tokens": params.max_new_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            req = client.build_request("POST", f"{self.base_url}/v1/chat/completions", json=payload)
            resp = await client.send(req, stream=True)
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                raise BackendError(f"vLLM returned HTTP {resp.status_code}: {body[:500]}")

            async def _watch_cancel() -> None:
                await cancel_event.wait()
                try:
                    await resp.aclose()
                except Exception:
                    pass

            watcher = asyncio.create_task(_watch_cancel())
            try:
                async for raw_line in resp.aiter_lines():
                    if cancel_event.is_set():
                        yield StreamDelta(finish_reason="cancelled")
                        return
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data_str = raw_line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    usage = obj.get("usage")
                    total_tokens: Optional[int] = None
                    if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                        total_tokens = int(usage["completion_tokens"])

                    choices = obj.get("choices") or []
                    text_delta = ""
                    finish_reason: Optional[str] = None
                    if choices:
                        c0 = choices[0]
                        delta_obj = c0.get("delta") or {}
                        text_delta = delta_obj.get("content") or ""
                        finish_reason = c0.get("finish_reason")

                    if text_delta or total_tokens is not None or finish_reason:
                        yield StreamDelta(
                            text=text_delta,
                            token_delta=1 if text_delta else 0,
                            total_tokens=total_tokens,
                            finish_reason=finish_reason,
                        )
            except (httpx.StreamClosed, httpx.ReadError, httpx.RemoteProtocolError):
                if cancel_event.is_set():
                    yield StreamDelta(finish_reason="cancelled")
                    return
                raise
            finally:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass
                await resp.aclose()


class HfRunner:
    name: BackendType = "hf"

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._log_file = None
        self._log_path = settings.data_dir / "logs" / "hf_worker.log"

    @property
    def base_url(self) -> str:
        return f"http://{self._settings.hf_worker_host}:{self._settings.hf_worker_port}"

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    async def _worker_health(self) -> Optional[dict]:
        if not self.is_running:
            return None
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                r = await client.get(f"{self.base_url}/health")
                if r.status_code == 200:
                    return r.json()
        except Exception:
            return None
        return None

    async def is_healthy(self) -> bool:
        data = await self._worker_health()
        return bool(data and data.get("status") in ("ready", "busy"))

    async def start(self) -> None:
        if self.is_running and await self.is_healthy():
            return
        await self.stop()

        hf_python = self._settings.hf_venv / "bin" / "python"
        if not hf_python.is_file():
            raise BackendPreflightError(f"HF venv python not found at {hf_python}.")
        if not self._settings.hf_worker_script.is_file():
            raise BackendPreflightError(f"HF worker script not found at {self._settings.hf_worker_script}.")

        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self._log_path.open("wb")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTHONUNBUFFERED"] = "1"

        cmd = [
            str(hf_python),
            str(self._settings.hf_worker_script),
            "--host",
            self._settings.hf_worker_host,
            "--port",
            str(self._settings.hf_worker_port),
            "--model-name",
            self._settings.model_name,
            "--direct-cuda-load",
            "--chunked-sam-attn",
            "--sam-chunk-size",
            str(self._settings.hf_sam_chunk_size),
        ]

        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._settings.startup_timeout_s
        while loop.time() < deadline:
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                tail = _tail_file(self._log_path)
                await self.stop()
                raise BackendError(f"HF worker exited early (rc={rc}). Log tail:\n{tail}")
            health = await self._worker_health()
            if health is not None:
                st = health.get("status")
                if st == "ready":
                    return
                if st == "error":
                    err = health.get("error") or "unknown load error"
                    await self.stop()
                    raise BackendError(f"HF worker failed to load model: {err}")
            await asyncio.sleep(0.5)

        tail = _tail_file(self._log_path)
        await self.stop()
        raise BackendError(f"Timed out waiting for HF worker readiness.\n{tail}")

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            await _terminate_process_group(proc, grace_s=8.0)
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None

    async def _signal_worker_cancel(self) -> None:
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                await client.post(f"{self.base_url}/cancel")
        except Exception:
            pass

    async def stream_generate(
        self,
        image_path: Path,
        params: GenerationParams,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[StreamDelta]:
        payload = {
            "image_path": str(image_path),
            "params": params.model_dump(),
        }
        timeout = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=30.0)
        hard_killed = False
        async with httpx.AsyncClient(timeout=timeout) as client:
            req = client.build_request("POST", f"{self.base_url}/generate", json=payload)
            resp = await client.send(req, stream=True)
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="replace")
                await resp.aclose()
                raise BackendError(f"HF worker returned HTTP {resp.status_code}: {body[:500]}")

            async def _watch_cancel() -> None:
                nonlocal hard_killed
                await cancel_event.wait()
                await self._signal_worker_cancel()
                await asyncio.sleep(self._settings.cancel_grace_s)
                if not resp.is_closed:
                    hard_killed = True
                    try:
                        await resp.aclose()
                    except Exception:
                        pass
                    await self.stop()

            watcher = asyncio.create_task(_watch_cancel())
            try:
                async for raw_line in resp.aiter_lines():
                    if not raw_line:
                        continue
                    try:
                        evt = json.loads(raw_line)
                    except json.JSONDecodeError:
                        continue
                    etype = evt.get("type")
                    if etype == "chunk":
                        yield StreamDelta(
                            text=evt.get("text") or "",
                            token_delta=int(evt.get("token_delta") or 0),
                            total_tokens=int(evt["total_tokens"]) if evt.get("total_tokens") is not None else None,
                        )
                    elif etype == "done":
                        yield StreamDelta(
                            total_tokens=int(evt["total_tokens"]) if evt.get("total_tokens") is not None else None,
                            finish_reason=evt.get("finish_reason") or "stop",
                        )
                        return
                    elif etype == "error":
                        raise BackendError(evt.get("message") or "HF worker inference error")
            except (httpx.StreamClosed, httpx.ReadError, httpx.RemoteProtocolError):
                if cancel_event.is_set() or hard_killed:
                    yield StreamDelta(finish_reason="cancelled")
                    return
                raise
            finally:
                watcher.cancel()
                try:
                    await watcher
                except asyncio.CancelledError:
                    pass
                await resp.aclose()


class BackendManager:
    """
    Coordinates exclusive single-GPU access between vLLM and HF Transformers backends.
    Enforces:
      - At most one model loaded on the 12 GB GPU at a time
      - 409 Conflict if switching is requested while a job is active
      - Clean subprocess teardown on switch and application shutdown
    """

    def __init__(
        self,
        settings: Settings,
        *,
        runners: Optional[dict[BackendType, BackendRunner]] = None,
        vram_probe: VramProbeFn = query_nvidia_smi_vram,
    ) -> None:
        self._settings = settings
        self._runners: dict[BackendType, BackendRunner] = runners or {
            "vllm": VllmRunner(settings),
            "hf": HfRunner(settings),
        }
        self._vram_probe = vram_probe
        self._lock = asyncio.Lock()
        self._current_backend: BackendType = settings.default_backend
        self._loaded_backend: Optional[BackendType] = None
        self._status: HealthStatus = "ready"
        self._active_job_id: Optional[str] = None
        self._error_detail: Optional[str] = None

    @property
    def current_backend(self) -> BackendType:
        return self._current_backend

    @property
    def active_job_id(self) -> Optional[str]:
        return self._active_job_id

    @property
    def status(self) -> HealthStatus:
        return self._status

    @property
    def error_detail(self) -> Optional[str]:
        return self._error_detail

    @property
    def model_loaded(self) -> bool:
        if self._loaded_backend is None:
            return False
        runner = self._runners.get(self._loaded_backend)
        return bool(runner and runner.is_running)

    def get_runner(self, backend: BackendType) -> BackendRunner:
        return self._runners[backend]

    async def get_health(self) -> dict:
        vram = await asyncio.to_thread(self._vram_probe)
        loaded = self.model_loaded
        status = self._status
        error_detail = self._error_detail
        if status == "ready" and self._loaded_backend is not None and not loaded:
            status = "error"
            error_detail = error_detail or f"Backend '{self._loaded_backend}' process exited unexpectedly."
        return {
            "backend": self._current_backend,
            "status": status,
            "active_job_id": self._active_job_id,
            "vram_used_mib": vram.used_mib,
            "vram_total_mib": vram.total_mib,
            "error_detail": error_detail,
            "model_loaded": loaded,
        }

    async def reserve_job_slot(self, job_id: str) -> None:
        """Atomically claim the single-GPU job slot or raise BackendBusyError."""
        async with self._lock:
            if self._active_job_id is not None:
                raise BackendBusyError(f"Another job ({self._active_job_id}) is already active.")
            if self._status == "switching":
                raise BackendBusyError("Backend is currently switching; please retry shortly.")
            self._active_job_id = job_id
            self._status = "busy"
            self._error_detail = None

    async def release_job_slot(self, job_id: str) -> None:
        async with self._lock:
            if self._active_job_id == job_id:
                self._active_job_id = None
                if self._status != "error":
                    self._status = "ready"

    async def _unload_all_locked(self) -> None:
        for name, runner in self._runners.items():
            if runner.is_running or self._loaded_backend == name:
                await runner.stop()
        self._loaded_backend = None

    async def switch_backend(self, target: BackendType) -> dict:
        if self._active_job_id is not None:
            raise BackendBusyError(f"Cannot switch backend while job {self._active_job_id} is active.")

        async with self._lock:
            if self._active_job_id is not None:
                raise BackendBusyError(f"Cannot switch backend while job {self._active_job_id} is active.")

            self._status = "switching"
            self._error_detail = None
            try:
                if self._loaded_backend != target or not self._runners[target].is_running:
                    await self._unload_all_locked()
                    await self._runners[target].start()
                    self._loaded_backend = target
                self._current_backend = target
                self._status = "ready"
            except Exception as exc:
                await self._unload_all_locked()
                self._current_backend = target
                self._status = "error"
                self._error_detail = str(exc)
                if isinstance(exc, BackendError):
                    raise
                raise BackendError(str(exc)) from exc

        return await self.get_health()

    async def ensure_backend_for_active_job(self, target: BackendType, job_id: str) -> BackendRunner:
        """Ensure target backend is running for the already-reserved job_id."""
        async with self._lock:
            if self._active_job_id != job_id:
                raise BackendError("Job does not hold active GPU slot.")
            runner = self._runners[target]
            if self._loaded_backend == target and runner.is_running:
                self._current_backend = target
                self._status = "busy"
                return runner

            self._status = "switching"
            self._error_detail = None
            try:
                await self._unload_all_locked()
                await runner.start()
                self._loaded_backend = target
                self._current_backend = target
                self._status = "busy"
                return runner
            except Exception as exc:
                await self._unload_all_locked()
                self._current_backend = target
                self._status = "error"
                self._error_detail = str(exc)
                if isinstance(exc, BackendError):
                    raise
                raise BackendError(str(exc)) from exc

    async def shutdown(self) -> None:
        async with self._lock:
            await self._unload_all_locked()
            self._active_job_id = None
            self._status = "ready"
