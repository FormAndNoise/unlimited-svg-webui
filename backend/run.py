"""Launch the Unlimited-SVG FastAPI backend strictly bound to 127.0.0.1."""
from __future__ import annotations

import uvicorn

from .config import Settings


def main() -> None:
    cfg = Settings.from_env()
    # Security boundary: never bind beyond loopback
    host = "127.0.0.1"
    uvicorn.run(
        "backend.app:app",
        host=host,
        port=cfg.api_port,
        log_level="info",
        access_log=True,
    )


if __name__ == "__main__":
    main()
