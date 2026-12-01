"""Vercel Serverless Function entrypoint exporting the FastAPI ASGI app."""

from __future__ import annotations

import pathlib
import sys

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from second_implementation.server import app  # noqa: E402,F401
