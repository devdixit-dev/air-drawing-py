"""Pytest configuration ensuring helium modules are importable."""

from __future__ import annotations

import sys
from pathlib import Path

HELIUM_DIR = str(Path(__file__).resolve().parent.parent)
if HELIUM_DIR not in sys.path:
    sys.path.insert(0, HELIUM_DIR)
