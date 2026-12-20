from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

BackendName = Literal["vllm", "hf"]


@dataclass(frozen=True)
class Settings:
    workspace_root: Path
    data_dir: Path
    vllm_venv: Path
    hf_venv: Path
    hf_worker_script: Path
    model_name: str = "baidu/Unlimited-SVG"
    served_model_name: str = "Unlimited-SVG"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    vllm_host: str = "127.0.0.1"
    vllm_port: int = 10000
    hf_worker_host: str = "127.0.0.1"
    hf_worker_port: int = 10001
    vllm_gpu_memory_utilization: float = 0.8
    vllm_max_model_len: int = 32768
    hf_sam_chunk_size: int = 1024
    default_backend: BackendName = "vllm"
    eager_load: bool = False
    max_upload_bytes: int = 25 * 1024 * 1024  # 25 MiB
    max_image_pixels: int = 100_000_000
    pad_size: int = 2048
    pad_color: tuple[int, int, int] = (127, 127, 127)
    startup_timeout_s: float = 300.0
    cancel_grace_s: float = 5.0
    sse_keepalive_s: float = 15.0

    @classmethod
    def from_env(cls, workspace_root: Path | None = None, data_dir: Path | None = None) -> "Settings":
        default_root = Path(__file__).resolve().parent.parent
        root = Path(
            workspace_root
            or os.environ.get("UNLIMITED_SVG_WORKSPACE", str(default_root))
        ).resolve()
        d_dir = Path(
            data_dir
            or os.environ.get("UNLIMITED_SVG_DATA_DIR", str(root / "backend_data"))
        ).resolve()
        default_be = os.environ.get("UNLIMITED_SVG_DEFAULT_BACKEND", "vllm").strip().lower()
        if default_be not in ("vllm", "hf"):
            default_be = "vllm"
        return cls(
            workspace_root=root,
            data_dir=d_dir,
            vllm_venv=Path(os.environ.get("UNLIMITED_SVG_VLLM_VENV", str(root / ".venv-svg-vllm"))),
            hf_venv=Path(os.environ.get("UNLIMITED_SVG_HF_VENV", str(root / ".venv-svg-hf"))),
            hf_worker_script=root / "backend" / "workers" / "hf_worker.py",
            api_host=os.environ.get("UNLIMITED_SVG_HOST", "127.0.0.1"),
            api_port=int(os.environ.get("UNLIMITED_SVG_PORT", "8000")),
            vllm_port=int(os.environ.get("UNLIMITED_SVG_VLLM_PORT", "10000")),
            hf_worker_port=int(os.environ.get("UNLIMITED_SVG_HF_PORT", "10001")),
            vllm_gpu_memory_utilization=float(os.environ.get("UNLIMITED_SVG_VLLM_GPU_MEM_UTIL", "0.8")),
            vllm_max_model_len=int(os.environ.get("UNLIMITED_SVG_VLLM_MAX_MODEL_LEN", "32768")),
            hf_sam_chunk_size=int(os.environ.get("UNLIMITED_SVG_HF_SAM_CHUNK_SIZE", "1024")),
            default_backend=default_be,  # type: ignore[arg-type]
            eager_load=os.environ.get("UNLIMITED_SVG_EAGER_LOAD", "0").lower() in ("1", "true", "yes"),
            max_upload_bytes=int(os.environ.get("UNLIMITED_SVG_MAX_UPLOAD_BYTES", str(25 * 1024 * 1024))),
        )