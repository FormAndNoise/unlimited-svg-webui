from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Optional

from .backends import BackendManager
from .config import Settings
from .loop_detector import LoopDetector
from .schemas import (
    BackendType,
    ChunkEventData,
    DoneEventData,
    FinishReason,
    GenerationParams,
    JobSnapshotResponse,
    JobStatus,
    ParseErrorInfo,
)
from .security import generate_safe_id, safe_subpath, validate_safe_id
from .xml_utils import extract_and_validate_svg


class JobNotFoundError(KeyError):
    """Raised when a job_id or input_id does not exist."""


@dataclass
class JobRecord:
    job_id: str
    input_id: str
    backend: BackendType
    params: GenerationParams
    job_dir: Path
    status: JobStatus = "queued"
    chunks: list[ChunkEventData] = field(default_factory=list)
    token_count: int = 0
    elapsed_ms: int = 0
    loop_suspected: bool = False
    done_event: Optional[DoneEventData] = None
    error_detail: Optional[str] = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: Optional[asyncio.Task] = None

    @property
    def is_terminal(self) -> bool:
        return self.status in ("completed", "cancelled", "error")

    @property
    def txt_url(self) -> str:
        return f"/api/jobs/{self.job_id}/artifacts/txt"

    @property
    def svg_url(self) -> Optional[str]:
        if self.done_event and self.done_event.valid_xml:
            return f"/api/jobs/{self.job_id}/artifacts/svg"
        return None

    def to_snapshot(self) -> JobSnapshotResponse:
        return JobSnapshotResponse(
            job_id=self.job_id,
            input_id=self.input_id,
            backend=self.backend,
            status=self.status,
            token_count=self.token_count,
            elapsed_ms=self.elapsed_ms,
            chunk_count=len(self.chunks),
            loop_suspected=self.loop_suspected,
            finish_reason=self.done_event.finish_reason if self.done_event else None,
            valid_xml=self.done_event.valid_xml if self.done_event else None,
            parse_error=self.done_event.parse_error if self.done_event else None,
            svg_url=self.svg_url,
            txt_url=self.txt_url,
            error_detail=self.error_detail,
        )


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _format_sse(event: str, data: dict, event_id: Optional[int] = None) -> str:
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(data, separators=(',', ':'))}")
    return "\n".join(lines) + "\n\n"


class JobManager:
    def __init__(self, settings: Settings, backend_manager: BackendManager) -> None:
        self._settings = settings
        self._backend_manager = backend_manager
        self._inputs_dir = settings.data_dir / "inputs"
        self._jobs_dir = settings.data_dir / "jobs"
        self._inputs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs_dir.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobRecord] = {}

    @property
    def inputs_dir(self) -> Path:
        return self._inputs_dir

    @property
    def jobs_dir(self) -> Path:
        return self._jobs_dir

    def resolve_padded_input(self, input_id: str) -> Path:
        validate_safe_id(input_id, "input_id")
        padded_path = safe_subpath(self._inputs_dir, input_id, "padded.png")
        if not padded_path.is_file():
            raise JobNotFoundError(f"Preprocessed input '{input_id}' not found.")
        return padded_path

    def _persist_meta(self, record: JobRecord) -> None:
        meta = {
            "job_id": record.job_id,
            "input_id": record.input_id,
            "backend": record.backend,
            "params": record.params.model_dump(),
            "status": record.status,
            "token_count": record.token_count,
            "elapsed_ms": record.elapsed_ms,
            "loop_suspected": record.loop_suspected,
            "done_event": record.done_event.model_dump() if record.done_event else None,
            "error_detail": record.error_detail,
        }
        _atomic_write_text(safe_subpath(record.job_dir, "meta.json"), json.dumps(meta, indent=2))

    def _load_job_from_disk(self, job_id: str) -> Optional[JobRecord]:
        validate_safe_id(job_id, "job_id")
        job_dir = safe_subpath(self._jobs_dir, job_id)
        meta_path = safe_subpath(job_dir, "meta.json")
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        chunks: list[ChunkEventData] = []
        chunks_path = safe_subpath(job_dir, "chunks.jsonl")
        if chunks_path.is_file():
            for line in chunks_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    chunks.append(ChunkEventData.model_validate_json(line))
        done_raw = meta.get("done_event")
        done_event = DoneEventData.model_validate(done_raw) if done_raw else None
        status = meta.get("status", "error")
        if status in ("queued", "running"):
            status = "error"
            error_detail = meta.get("error_detail") or "Server restarted while job was running."
        else:
            error_detail = meta.get("error_detail")
        record = JobRecord(
            job_id=meta["job_id"],
            input_id=meta["input_id"],
            backend=meta["backend"],
            params=GenerationParams.model_validate(meta.get("params") or {}),
            job_dir=job_dir,
            status=status,
            chunks=chunks,
            token_count=int(meta.get("token_count", 0)),
            elapsed_ms=int(meta.get("elapsed_ms", 0)),
            loop_suspected=bool(meta.get("loop_suspected", False)),
            done_event=done_event,
            error_detail=error_detail,
        )
        return record

    def get_job(self, job_id: str) -> JobRecord:
        validate_safe_id(job_id, "job_id")
        rec = self._jobs.get(job_id)
        if rec is not None:
            return rec
        loaded = self._load_job_from_disk(job_id)
        if loaded is None:
            raise JobNotFoundError(f"Job '{job_id}' not found.")
        self._jobs[job_id] = loaded
        return loaded

    async def create_job(
        self,
        *,
        input_id: str,
        backend: Optional[BackendType],
        params: GenerationParams,
    ) -> str:
        padded_path = self.resolve_padded_input(input_id)
        target_backend: BackendType = backend or self._backend_manager.current_backend
        job_id = generate_safe_id()

        await self._backend_manager.reserve_job_slot(job_id)

        try:
            job_dir = safe_subpath(self._jobs_dir, job_id)
            job_dir.mkdir(parents=True, exist_ok=True)
            record = JobRecord(
                job_id=job_id,
                input_id=input_id,
                backend=target_backend,
                params=params,
                job_dir=job_dir,
                status="queued",
            )
            self._persist_meta(record)
            self._jobs[job_id] = record
            record.task = asyncio.create_task(self._run_job(record, padded_path))
            return job_id
        except Exception:
            await self._backend_manager.release_job_slot(job_id)
            raise

    async def cancel_job(self, job_id: str) -> JobRecord:
        record = self.get_job(job_id)
        if not record.is_terminal:
            record.cancel_event.set()
            async with record.condition:
                record.condition.notify_all()
        return record

    async def _run_job(self, record: JobRecord, padded_path: Path) -> None:
        t0 = time.perf_counter()
        first_tok_t: Optional[float] = None
        detector = LoopDetector()
        chunks_path = safe_subpath(record.job_dir, "chunks.jsonl")
        raw_parts: list[str] = []
        finish_reason_from_backend: Optional[str] = None

        try:
            record.status = "running"
            self._persist_meta(record)

            if not record.cancel_event.is_set():
                runner = await self._backend_manager.ensure_backend_for_active_job(record.backend, record.job_id)
            else:
                runner = None

            if runner is not None and not record.cancel_event.is_set():
                with chunks_path.open("a", encoding="utf-8") as chunk_fp:
                    async for delta in runner.stream_generate(padded_path, record.params, record.cancel_event):
                        now = time.perf_counter()
                        if delta.total_tokens is not None:
                            record.token_count = max(record.token_count, delta.total_tokens)
                        elif delta.token_delta > 0:
                            record.token_count += delta.token_delta

                        if delta.finish_reason:
                            finish_reason_from_backend = delta.finish_reason

                        if delta.text:
                            if first_tok_t is None:
                                first_tok_t = now
                            raw_parts.append(delta.text)
                            elapsed_ms = max(0, int((now - t0) * 1000))
                            record.elapsed_ms = elapsed_ms
                            decode_s = now - first_tok_t
                            if decode_s > 0.02 and record.token_count > 1:
                                tps = round((record.token_count - 1) / decode_s, 2)
                            elif elapsed_ms > 0:
                                tps = round(record.token_count / (elapsed_ms / 1000.0), 2)
                            else:
                                tps = 0.0

                            record.loop_suspected = detector.feed(delta.text)
                            chunk = ChunkEventData(
                                offset=len(record.chunks),
                                text=delta.text,
                                token_count=record.token_count,
                                tokens_per_sec=tps,
                                elapsed_ms=elapsed_ms,
                                loop_suspected=record.loop_suspected,
                            )
                            record.chunks.append(chunk)
                            chunk_fp.write(chunk.model_dump_json() + "\n")
                            chunk_fp.flush()

                            async with record.condition:
                                record.condition.notify_all()

                        if record.cancel_event.is_set():
                            finish_reason_from_backend = "cancelled"
                            break

            record.elapsed_ms = max(0, int((time.perf_counter() - t0) * 1000))
            raw_text = "".join(raw_parts)
            _atomic_write_text(safe_subpath(record.job_dir, "output.txt"), raw_text)

            validation = extract_and_validate_svg(raw_text)
            svg_url: Optional[str] = None
            if validation.valid_xml and validation.svg_text is not None:
                _atomic_write_text(safe_subpath(record.job_dir, "output.svg"), validation.svg_text)
                svg_url = f"/api/jobs/{record.job_id}/artifacts/svg"

            final_reason: FinishReason
            if record.cancel_event.is_set() or finish_reason_from_backend == "cancelled":
                final_reason = "cancelled"
                record.status = "cancelled"
            elif finish_reason_from_backend == "length":
                final_reason = "length"
                record.status = "completed"
            else:
                final_reason = "stop"
                record.status = "completed"

            record.done_event = DoneEventData(
                finish_reason=final_reason,
                valid_xml=validation.valid_xml,
                svg_text=validation.svg_text,
                parse_error=validation.parse_error,
                svg_url=svg_url,
                txt_url=record.txt_url,
                token_count=record.token_count,
                elapsed_ms=record.elapsed_ms,
            )
            self._persist_meta(record)

            async with record.condition:
                record.condition.notify_all()
        except Exception as exc:
            record.elapsed_ms = max(0, int((time.perf_counter() - t0) * 1000))
            raw_text = "".join(raw_parts)
            try:
                _atomic_write_text(safe_subpath(record.job_dir, "output.txt"), raw_text)
            except Exception:
                pass
            record.status = "error"
            record.error_detail = str(exc)
            self._persist_meta(record)
            async with record.condition:
                record.condition.notify_all()
        finally:
            await self._backend_manager.release_job_slot(record.job_id)

    async def stream_sse(self, job_id: str, offset: int = 0) -> AsyncIterator[str]:
        record = self.get_job(job_id)
        cursor = max(0, offset)

        while True:
            # Flush any buffered chunks >= cursor
            while cursor < len(record.chunks):
                chunk = record.chunks[cursor]
                yield _format_sse("chunk", chunk.model_dump(), event_id=cursor)
                cursor += 1

            if record.is_terminal:
                if record.status == "error":
                    yield _format_sse(
                        "error",
                        {
                            "message": record.error_detail or "Inference job failed.",
                            "txt_url": record.txt_url,
                        },
                    )
                elif record.done_event is not None:
                    yield _format_sse("done", record.done_event.model_dump())
                return

            async with record.condition:
                if cursor < len(record.chunks) or record.is_terminal:
                    continue
                try:
                    await asyncio.wait_for(
                        record.condition.wait(),
                        timeout=self._settings.sse_keepalive_s,
                    )
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"

    def resolve_artifact_path(self, job_id: str, artifact_type: str) -> Path:
        record = self.get_job(job_id)
        if artifact_type == "txt":
            path = safe_subpath(record.job_dir, "output.txt")
            if not path.is_file():
                raise JobNotFoundError(f"Text artifact for job '{job_id}' is not available yet.")
            return path
        if artifact_type == "svg":
            if not (record.done_event and record.done_event.valid_xml):
                raise JobNotFoundError(f"Valid SVG artifact for job '{job_id}' is not available.")
            path = safe_subpath(record.job_dir, "output.svg")
            if not path.is_file():
                raise JobNotFoundError(f"SVG artifact file for job '{job_id}' not found.")
            return path
        raise ValueError(f"Unsupported artifact type: {artifact_type}")

    async def shutdown(self) -> None:
        # Cancel any running tasks cleanly before shutting down GPU backends
        tasks = []
        for rec in list(self._jobs.values()):
            if not rec.is_terminal:
                rec.cancel_event.set()
            if rec.task is not None and not rec.task.done():
                tasks.append(rec.task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
