"""Vercel entry point. vercel.json routes every /api/* request here."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.main import app  # noqa: E402,F401
