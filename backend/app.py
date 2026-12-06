from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .backends import BackendBusyError, BackendError, BackendManager, BackendPreflightError, BackendRunner
from .config import Settings
from .jobs import JobManager, JobNotFoundError
from .preprocess import PreprocessError, preprocess_image_bytes
from .schemas import (
    BackendSwitchRequest,
    BackendType,
    CancelJobResponse,
    CreateJobRequest,
    CreateJobResponse,
    HealthResponse,
    JobSnapshotResponse,
    PreprocessResponse,
)
from .security import (
    IMAGE_PREVIEW_HEADERS,
    SVG_DOWNLOAD_HEADERS,
    TEXT_DOWNLOAD_HEADERS,
    InvalidIdentifierError,
)
from .vram import VramProbeFn, query_nvidia_smi_vram


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        piece = await upload.read(chunk_size)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            raise PreprocessError(
                413,
                f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB.",
            )
        chunks.append(piece)
    return b"".join(chunks)


def create_app(
    settings: Optional[Settings] = None,
    *,
    runners: Optional[dict[BackendType, BackendRunner]] = None,
    vram_probe: VramProbeFn = query_nvidia_smi_vram,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    backend_manager = BackendManager(cfg, runners=runners, vram_probe=vram_probe)
    job_manager = JobManager(cfg, backend_manager)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        eager_task: Optional[asyncio.Task] = None
        if cfg.eager_load:
            async def _boot_default() -> None:
                try:
                    await backend_manager.switch_backend(cfg.default_backend)
                except Exception:
                    pass

            eager_task = asyncio.create_task(_boot_default())
        try:
            yield
        finally:
            if eager_task is not None and not eager_task.done():
                eager_task.cancel()
                try:
                    await eager_task
                except asyncio.CancelledError:
                    pass
            await job_manager.shutdown()
            await backend_manager.shutdown()

    app = FastAPI(
        title="Unlimited-SVG Local Backend",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.backend_manager = backend_manager
    app.state.job_manager = job_manager

    @app.get("/api/health", response_model=HealthResponse)
    async def api_health() -> HealthResponse:
        data = await backend_manager.get_health()
        return HealthResponse(**data)

    @app.post("/api/backend/switch", response_model=HealthResponse)
    async def api_backend_switch(req: BackendSwitchRequest) -> HealthResponse:
        try:
            data = await backend_manager.switch_backend(req.backend)
            return HealthResponse(**data)
        except BackendBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (BackendPreflightError, BackendError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/preprocess", response_model=PreprocessResponse)
    async def api_preprocess(file: UploadFile = File(...)) -> PreprocessResponse:
        try:
            raw_bytes = await _read_upload_bounded(file, cfg.max_upload_bytes)
            result = await asyncio.to_thread(
                preprocess_image_bytes,
                raw_bytes,
                content_type=file.content_type,
                inputs_dir=job_manager.inputs_dir,
                max_upload_bytes=cfg.max_upload_bytes,
                max_image_pixels=cfg.max_image_pixels,
                pad_size=cfg.pad_size,
                pad_color=cfg.pad_color,
            )
            return PreprocessResponse(
                input_id=result.input_id,
                orig_width=result.orig_width,
                orig_height=result.orig_height,
                had_alpha=result.had_alpha,
                exif_transposed=result.exif_transposed,
                padded_preview_url=result.padded_preview_url,
            )
        except PreprocessError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        finally:
            await file.close()

    @app.get("/api/inputs/{input_id}/padded.png")
    async def api_get_padded_input(input_id: str) -> FileResponse:
        try:
            padded_path = job_manager.resolve_padded_input(input_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return FileResponse(
            path=str(padded_path),
            media_type="image/png",
            headers=IMAGE_PREVIEW_HEADERS,
        )

    @app.post("/api/jobs", response_model=CreateJobResponse)
    async def api_create_job(req: CreateJobRequest) -> CreateJobResponse:
        try:
            job_id = await job_manager.create_job(
                input_id=req.input_id,
                backend=req.backend,
                params=req.params,
            )
            return CreateJobResponse(job_id=job_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except BackendBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}", response_model=JobSnapshotResponse)
    async def api_get_job(job_id: str) -> JobSnapshotResponse:
        try:
            record = job_manager.get_job(job_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return record.to_snapshot()

    @app.get("/api/jobs/{job_id}/stream")
    async def api_stream_job(
        job_id: str,
        offset: Optional[int] = Query(default=None, ge=0),
        last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        try:
            # Validate existence and ID format upfront before streaming headers
            job_manager.get_job(job_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        effective_offset = 0
        if offset is not None:
            effective_offset = offset
        elif last_event_id is not None:
            try:
                parsed = int(last_event_id.strip())
                if parsed >= 0:
                    effective_offset = parsed + 1
            except ValueError:
                effective_offset = 0

        return StreamingResponse(
            job_manager.stream_sse(job_id, offset=effective_offset),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel", response_model=CancelJobResponse)
    async def api_cancel_job(job_id: str) -> CancelJobResponse:
        try:
            record = await job_manager.cancel_job(job_id)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return CancelJobResponse(
            job_id=record.job_id,
            status=record.status if record.is_terminal else "cancelling",
        )

    @app.get("/api/jobs/{job_id}/artifacts/{artifact_type}")
    async def api_get_artifact(
        job_id: str,
        artifact_type: Literal["svg", "txt"],
    ) -> FileResponse:
        try:
            path = job_manager.resolve_artifact_path(job_id, artifact_type)
        except InvalidIdentifierError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        if artifact_type == "svg":
            headers = {
                **SVG_DOWNLOAD_HEADERS,
                "Content-Disposition": f'attachment; filename="{job_id}.svg"',
            }
            return FileResponse(
                path=str(path),
                media_type="image/svg+xml; charset=utf-8",
                headers=headers,
            )

        headers = {
            **TEXT_DOWNLOAD_HEADERS,
            "Content-Disposition": f'attachment; filename="{job_id}.txt"',
        }
        return FileResponse(
            path=str(path),
            media_type="text/plain; charset=utf-8",
            headers=headers,
        )

    return app


app = create_app()
