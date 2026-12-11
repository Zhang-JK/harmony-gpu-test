"""Host-side helpers for tools/hgt.py (standard library only)."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALGO_DIR = os.path.join(ROOT, "algorithms")
