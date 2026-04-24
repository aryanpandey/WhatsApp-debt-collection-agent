"""Entrypoint to run localhost web UI for chat + observability."""

from __future__ import annotations

import uvicorn


if __name__ == "__main__":
    uvicorn.run(
        "src.local_runtime.web_app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
