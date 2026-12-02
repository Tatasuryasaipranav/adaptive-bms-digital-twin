"""Vercel Serverless Function entrypoint for Implementation 3 (Production EV BMS Studio)."""

from __future__ import annotations

import pathlib
import sys

THIS_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from server import app  # noqa: E402,F401
