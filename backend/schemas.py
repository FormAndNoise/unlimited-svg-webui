from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


BackendType = Literal["vllm", "hf"]
HealthStatus = Literal["ready", "switching", "busy", "error"]
JobStatus = Literal["queued", "running", "completed", "cancelled", "error"]
FinishReason = Literal["stop", "length", "cancelled", "error"]


class HealthResponse(BaseModel):
    backend: BackendType
    status: HealthStatus
    active_job_id: Optional[str] = None
    vram_used_mib: int = 0
    vram_total_mib: int = 0
    error_detail: Optional[str] = None
    model_loaded: bool = False


class BackendSwitchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: BackendType


class PreprocessResponse(BaseModel):
    input_id: str
    orig_width: int
    orig_height: int
    had_alpha: bool
    exif_transposed: bool
    padded_preview_url: str


class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    do_sample: bool = False
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    top_p: float = Field(default=1.0, ge=0.1, le=1.0)
    top_k: int = Field(default=0, ge=0, le=200)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=1.5)
    max_new_tokens: int = Field(default=30000, ge=1, le=30000)


class CreateJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_id: str
    backend: Optional[BackendType] = None
    params: GenerationParams = Field(default_factory=GenerationParams)


class CreateJobResponse(BaseModel):
    job_id: str


class CancelJobResponse(BaseModel):
    job_id: str
    status: str


class ParseErrorInfo(BaseModel):
    line: int
    col: int
    message: str


class ChunkEventData(BaseModel):
    offset: int
    text: str
    token_count: int
    tokens_per_sec: float
    elapsed_ms: int
    loop_suspected: bool


class DoneEventData(BaseModel):
    finish_reason: FinishReason
    valid_xml: bool
    svg_text: Optional[str] = None
    parse_error: Optional[ParseErrorInfo] = None
    svg_url: Optional[str] = None
    txt_url: str
    token_count: int = 0
    elapsed_ms: int = 0


class JobSnapshotResponse(BaseModel):
    job_id: str
    input_id: str
    backend: BackendType
    status: JobStatus
    token_count: int
    elapsed_ms: int
    chunk_count: int
    loop_suspected: bool
    finish_reason: Optional[FinishReason] = None
    valid_xml: Optional[bool] = None
    parse_error: Optional[ParseErrorInfo] = None
    svg_url: Optional[str] = None
    txt_url: str
    error_detail: Optional[str] = None
