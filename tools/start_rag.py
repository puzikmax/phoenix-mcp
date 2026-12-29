#!/usr/bin/env python3
"""Ensure the background RAG service (npu-encoder) is running.

Used by the desktop launcher before starting tools/opencode_monitor.pyw.
Starts the daemon with the same configuration as MCP autostart
(Qwen3-Embedding + Qwen3-Reranker, port from NPU_RAG_ENGINE_URL, log in
%LOCALAPPDATA%/npu-rag/engine.log) unless it is already healthy.

Stdlib only; works with any Python 3.8+.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "server"))

from npu_rag_mcp import config, engine_client  # noqa: E402


def _log_path() -> Path:
    return config.data_home() / "launcher.log"


def _log(message: str) -> None:
    try:
        path = _log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with path.open("a", encoding="utf-8") as f:
            f.write(f"{ts} [start_rag] {message}\n")
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Ensure npu-encoder daemon for npu-rag is running."
    )
    ap.add_argument(
        "--model",
        default=None,
        help="embedding model key (default: NPU_RAG_EMBED_MODEL or qwen3-embedding-0.6b)",
    )
    ap.add_argument(
        "--no-reranker",
        action="store_true",
        help="start engine without the reranker",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="engine startup timeout in seconds (default: NPU_RAG_ENGINE_START_TIMEOUT or 30)",
    )
    args = ap.parse_args(argv)

    if not config.embed_enabled():
        msg = "NPU_RAG_EMBED=0: embeddings disabled, engine not started"
        print(msg, file=sys.stderr)
        _log(msg)
        return 0

    model_key = args.model or config.embed_model_key()
    spec = config.model_spec(model_key)
    if spec is None:
        msg = f"unknown embedding model: {model_key!r}"
        print(msg, file=sys.stderr)
        _log(msg)
        return 2

    with_reranker = (not args.no_reranker) and config.rerank_enabled()
    client = engine_client.EngineClient()
    t0 = time.perf_counter()
    try:
        health = client.ensure(
            spec,
            start_timeout=args.timeout,
            with_reranker=with_reranker,
        )
    except Exception as exc:  # noqa: BLE001
        msg = f"engine unavailable: {exc}"
        print(msg, file=sys.stderr)
        _log(msg)
        return 1

    dt_ms = (time.perf_counter() - t0) * 1000.0
    model = health.get("model", "?")
    dim = health.get("dim", "?")
    rer = health.get("reranker") or {}
    rer_text = (
        f" {rer.get('model', '?')}" if isinstance(rer, dict) and rer else " off"
    )
    msg = (
        f"engine ready: {model} dim={dim} pid={health.get('pid', '?')} "
        f"reranker={rer_text} ({dt_ms:.0f} ms)"
    )
    print(msg)
    _log(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
