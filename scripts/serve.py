#!/usr/bin/env python3
"""Entry point for the serving API (local development)."""

import sys
from pathlib import Path

# Ensure the project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from src.serving.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "src.serving.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=(settings.environment == "development"),
    )


if __name__ == "__main__":
    main()
