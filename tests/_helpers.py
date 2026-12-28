"""Test helpers (path bootstrap + temp workspace utilities)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = ROOT / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def wait_idle(indexer, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    seen_busy_or_done = False
    while time.time() < deadline:
        snap = indexer.snapshot()
        if snap["busy"] or snap["pending"]:
            seen_busy_or_done = True
        elif seen_busy_or_done or not snap["pending"]:
            # Give the worker a moment to pick up a just-triggered request.
            time.sleep(0.05)
            snap2 = indexer.snapshot()
            if not snap2["busy"] and not snap2["pending"]:
                return
        time.sleep(0.02)
    raise AssertionError(f"indexer did not become idle: {indexer.snapshot()}")
