#!/usr/bin/env python3
"""Benchmark MCP background embedding backfill on realistic long chunks.

Creates a temporary workspace with N single-chunk documents of ~512 tokens
(each truncated at the model's max_pos=512), starts the real npu-rag-mcp stdio
server with an isolated NPU_RAG_HOME, waits for auto-start of npu-encoder and
full vector coverage, and prints indexing/embedding throughput from rag_status.

Usage (fastflow Python):
  python engine/tools/bench_mcp_long_chunks.py --model e5-small
  python engine/tools/bench_mcp_long_chunks.py --model qwen3-embedding-0.6b
      [--url http://127.0.0.1:17653] [--chunks 16]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_mcp_hybrid import McpProc, http_health, parse_status, shutdown_engine  # noqa: E402

_SENTENCE = (
    "The distributed accelerator pipeline processes quantized matrix tiles while observing "
    "memory bandwidth limits, scheduling double buffered transfers, and synchronizing worker "
    "queues for each transformer layer. "
)


def make_fixture(ws: Path, count: int) -> None:
    docs = ws / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        body = (_SENTENCE * 24).strip()  # ~2900 chars -> >512 tokens
        (docs / f"long_{i:02d}.md").write_text(
            f"# Long document {i}\n\n{body}\n", encoding="utf-8"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e5-small")
    ap.add_argument("--url", default="http://127.0.0.1:17653")
    ap.add_argument("--chunks", type=int, default=16)
    opts = ap.parse_args()
    if http_health(opts.url) is not None:
        print(f"FAIL: engine already running at {opts.url}; shut it down first")
        return 1
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        ws, home = base / "ws", base / "home"
        ws.mkdir()
        make_fixture(ws, opts.chunks)
        proc = None
        try:
            t0 = time.perf_counter()
            proc = McpProc(ws, home, opts.model, opts.url)
            init = proc.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "bench-mcp-long-chunks", "version": "0"},
                },
            )
            if "result" not in init:
                print("FAIL: initialize:", init)
                return 1
            proc.notify("notifications/initialized")
            start_ms = (time.perf_counter() - t0) * 1000.0
            t_start = time.perf_counter()
            st_text, _ = proc.call_tool("rag_status")
            st = parse_status(st_text)
            deadline = time.time() + 600
            while time.time() < deadline:
                cov = st.get("coverage")
                if (
                    cov
                    and cov[1] == opts.chunks
                    and cov[0] == cov[1]
                    and st.get("phase") == "idle"
                    and st.get("engine_running")
                ):
                    break
                time.sleep(0.2)
                st_text, _ = proc.call_tool("rag_status")
                st = parse_status(st_text)
            else:
                print("FAIL: backfill timeout; last status:\n" + st["raw"])
                return 1
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            chunks = st.get("chunks", 0)
            sec = st.get("embed_seconds", 0.0)
            toks = st.get("tokens", 0)
            print(f"model={opts.model} url={opts.url} chunks={opts.chunks}")
            print(f"mcp_start_ms={start_ms:.1f}")
            print(
                f"backfill: coverage={st['coverage']} wall={wall_ms:.0f} ms "
                f"embed={sec:.2f}s chunks/s={st.get('chunks_per_s', 0):.2f} "
                f"tokens={toks} tokens/s={(toks / sec if sec > 0 else 0):.1f} "
                f"last_batch_ms={st.get('last_batch_ms', 0):.1f}"
            )
            print(
                f"engine: model={st.get('engine_model')} dim={st.get('engine_dim')} "
                f"init_ms={st.get('engine_init_ms')} pid={st.get('engine_pid')}"
            )
            if chunks != opts.chunks or toks < opts.chunks * 500:
                print(f"FAIL: expected {opts.chunks} long chunks (~512 tokens each), got chunks={chunks} tokens={toks}")
                return 1
            print("PASS")
            return 0
        finally:
            if proc is not None:
                proc.close()
            shutdown_engine(opts.url)


if __name__ == "__main__":
    raise SystemExit(main())
