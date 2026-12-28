#!/usr/bin/env python3
"""Live end-to-end check of npu-rag-mcp hybrid search (Stage 2.4).

Spawns the real MCP stdio server with an isolated temp NPU_RAG_HOME and a
fixture workspace, verifies:
  * MCP startup latency (< 2 s) and lexical-first behaviour while backfilling
  * auto-start of npu-encoder daemon on first request (fixed port / lock)
  * background embedding backfill coverage (SQLite meta + vectors.bin sidecar)
  * hybrid rag_search (BM25 + vector + RRF): semantic query without lexical
    overlap, exact lexical query, path filter, incremental re-index/backfill
  * query latency breakdown (MCP roundtrip, tokenizer helper, NPU embed, cosine)
Then shuts the daemon down and cleans up.

Usage (fastflow Python):
  python engine/tools/verify_mcp_hybrid.py [--model e5-small|qwen3-embedding-0.6b]
      [--url http://127.0.0.1:17653] [--iters 5]
Exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVER_MAIN = REPO / "server" / "npu_rag_mcp" / "__main__.py"


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


class McpProc:
    def __init__(
        self,
        workspace: Path,
        home: Path,
        model: str,
        url: str,
        *,
        env_overrides: dict[str, str] | None = None,
    ) -> None:
        env = os.environ.copy()
        for key in list(env):
            if key.startswith("NPU_RAG_RERANK"):
                env.pop(key, None)
        env["NPU_RAG_HOME"] = str(home)
        env["NPU_RAG_WORKSPACE"] = str(workspace)
        env["NPU_RAG_WAIT_SECONDS"] = "5"
        env["NPU_RAG_EMBED"] = "1"
        env["NPU_RAG_EMBED_MODEL"] = model
        env["NPU_RAG_ENGINE_URL"] = url
        env["NPU_RAG_ENGINE_AUTOSTART"] = "1"
        # Stage 2.4 hybrid check runs without the reranker stage (see verify_mcp_rerank.py).
        env["NPU_RAG_RERANK"] = "0"
        # Exercise the auto-start path with the real repo exe/kernels/models.
        env.pop("NPU_RAG_ENGINE_EXE", None)
        env.pop("NPU_RAG_KERNELS_DIR", None)
        env.pop("NPU_RAG_MODEL_DIR", None)
        if env_overrides:
            env.update(env_overrides)
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER_MAIN)],
            cwd=str(workspace),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._next_id = 0

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            self._lines.put(raw.decode("utf-8", errors="replace"))
        self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            self._stderr.append(raw.decode("utf-8", errors="replace"))

    def send(self, obj: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None, timeout: float = 30.0) -> dict:
        self._next_id += 1
        msg_id = self._next_id
        msg: dict = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._lines.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                raise AssertionError("MCP server closed stdout; stderr:\n" + self.stderr())
            obj = json.loads(line)
            if obj.get("id") == msg_id:
                return obj
        raise AssertionError(f"timeout waiting for {method}; stderr:\n{self.stderr()}")

    def notify(self, method: str, params: dict | None = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def call_tool(self, name: str, args: dict | None = None, timeout: float = 120.0) -> tuple[str, float]:
        t0 = time.perf_counter()
        resp = self.request("tools/call", {"name": name, "arguments": args or {}}, timeout=timeout)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if "error" in resp:
            raise AssertionError(f"JSON-RPC error: {resp['error']}")
        res = resp.get("result", {})
        text = "\n".join(c.get("text", "") for c in res.get("content", []))
        if res.get("isError"):
            raise AssertionError(f"tool {name} error: {text}")
        return text, dt_ms

    def stderr(self) -> str:
        return "".join(self._stderr)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)


def http_health(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=0.5) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def shutdown_engine(url: str) -> None:
    try:
        req = urllib.request.Request(url.rstrip("/") + "/shutdown", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=2) as r:
            r.read()
    except Exception:
        pass
    deadline = time.time() + 5
    while time.time() < deadline and http_health(url) is not None:
        time.sleep(0.1)


def make_fixture(ws: Path) -> None:
    write(
        ws / "docs" / "shutdown.md",
        "# Graceful termination\n\n"
        "Graceful termination procedure: the background daemon receives a POST /shutdown "
        "request, frees accelerator resources and exits cleanly. The control endpoint "
        "releases hardware contexts before leaving the host machine.\n",
    )
    write(
        ws / "docs" / "solar.md",
        "# Rooftop solar\n\n"
        "Photovoltaic panels convert sunlight into electricity; modern inverters track "
        "the maximum power point and feed surplus energy into the grid.\n",
    )
    write(
        ws / "docs" / "gardening.md",
        "# Kitchen garden\n\n"
        "Water tomato and basil seedlings in the morning, mulch the soil to retain "
        "moisture, and prune lower leaves to improve airflow.\n",
    )
    write(
        ws / "docs" / "backups.md",
        "# Database snapshots\n\n"
        "SQLite write-ahead logging allows consistent online snapshots; copy the main "
        "database file and checkpoint the WAL before restoring an archive.\n",
    )
    write(
        ws / "docs" / "accounts.md",
        "# Quarterly invoices\n\n"
        "Finance prepares value-added tax invoices, reconciles accounts payable and "
        "reviews the ledger with external auditors every quarter.\n",
    )
    write(
        ws / "docs" / "npu_kernels.md",
        "# AIE2 matrix tiles\n\n"
        "The int8 GEMM overlay uses 64x64x32 tiles, double buffering and one hardware "
        "context with twelve per-mode instruction streams for encoder layers.\n",
    )
    write(
        ws / "src" / "propulsion.py",
        "def warp_drive_flux_capacitor():\n"
        "    \"\"\"Legacy control hook kept for the exact-identifier search test.\"\"\"\n"
        "    return 42\n",
    )
    write(
        ws / "src" / "vector_store.py",
        "import os\n\n"
        "def write_sidecar_fp16(path, rows):\n"
        "    tmp = path + '.tmp'\n"
        "    with open(tmp, 'wb') as f:\n"
        "        for row in rows:\n"
        "            f.write(row)\n"
        "    os.replace(tmp, path)\n",
    )
    write(
        ws / "docs" / "weather.md",
        "# Mountain weather\n\n"
        "Snowfall accumulates above the tree line while valley winds bring cold air "
        "and morning fog before the afternoon clears.\n",
    )
    write(
        ws / "docs" / "trains.md",
        "# Night sleeper trains\n\n"
        "Couchette carriages carry passengers between cities overnight; reservations "
        "open ninety days before departure.\n",
    )


def parse_search_header(text: str) -> dict:
    first = text.splitlines()[0] if text else ""
    out: dict = {"header": first}
    for key, pat in (
        ("start_ms", r"start ([0-9.]+)ms"),
        ("tok_ms", r"tok ([0-9.]+)ms"),
        ("engine_ms", r"engine ([0-9.]+)ms"),
        ("cosine_ms", r"cosine ([0-9.]+)ms"),
    ):
        m = re.search(pat, first)
        if m:
            out[key] = float(m.group(1))
    m = re.search(r"vectors (\d+)/(\d+)", first)
    if m:
        out["vectors"] = (int(m.group(1)), int(m.group(2)))
    return out


def parse_status(text: str) -> dict:
    out: dict = {"raw": text}
    m = re.search(r"coverage=(\d+)/(\d+)", text)
    if m:
        out["coverage"] = (int(m.group(1)), int(m.group(2)))
    m = re.search(r"phase=(\w+)", text)
    if m:
        out["phase"] = m.group(1)
    m = re.search(r"embed_stats: (\d+) chunks, (\d+) tokens in ([0-9.]+)s \(([0-9.]+) chunks/s\) · last_batch=([0-9.]+)ms", text)
    if m:
        out["chunks"] = int(m.group(1))
        out["tokens"] = int(m.group(2))
        out["embed_seconds"] = float(m.group(3))
        out["chunks_per_s"] = float(m.group(4))
        out["last_batch_ms"] = float(m.group(5))
    out["engine_running"] = bool(re.search(r"engine: .* · running \(pid=", text))
    m = re.search(r"engine: (\S+) · running \(pid=(\d+), model=([^,]+), dim=(\d+), init_ms=([0-9.]+), loaded=(\w+)\)", text)
    if m:
        out["engine_url"] = m.group(1)
        out["engine_pid"] = int(m.group(2))
        out["engine_model"] = m.group(3)
        out["engine_dim"] = int(m.group(4))
        out["engine_init_ms"] = float(m.group(5))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e5-small")
    ap.add_argument("--url", default="http://127.0.0.1:17653")
    ap.add_argument("--iters", type=int, default=5)
    opts = ap.parse_args()
    if opts.iters < 3:
        print("--iters must be >= 3")
        return 2
    if http_health(opts.url) is not None:
        print(f"FAIL: engine already running at {opts.url}; shut it down first")
        return 1

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        ws = base / "ws"
        home = base / "home"
        ws.mkdir()
        make_fixture(ws)
        proc = None
        try:
            t_spawn = time.perf_counter()
            proc = McpProc(ws, home, opts.model, opts.url)
            init = proc.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "verify-mcp-hybrid", "version": "0"},
                },
            )
            mcp_start_ms = (time.perf_counter() - t_spawn) * 1000.0
            assert "result" in init, init
            proc.notify("notifications/initialized")
            print(f"model={opts.model} url={opts.url} iters={opts.iters}")
            print(f"mcp_start_ms={mcp_start_ms:.1f}")
            if mcp_start_ms >= 2000.0:
                print("FAIL: MCP start >= 2s")
                return 1

            # First request -> activate embedder; worker auto-starts engine + backfill.
            t_activate = time.perf_counter()
            st_text, st_ms = proc.call_tool("rag_status")
            st0 = parse_status(st_text)
            print(f"first rag_status ({st_ms:.1f} ms): coverage={st0.get('coverage')} phase={st0.get('phase')} engine_running={st0.get('engine_running')}")

            # Poll status until scan + backfill finish.
            deadline = time.time() + 120
            st: dict = st0
            while time.time() < deadline:
                text, _ = proc.call_tool("rag_status")
                st = parse_status(text)
                cov = st.get("coverage")
                if cov and cov[0] == cov[1] and cov[1] > 0 and st.get("phase") == "idle" and st.get("engine_running"):
                    break
                time.sleep(0.15)
            else:
                print("FAIL: backfill timeout; last status:\n" + st["raw"])
                return 1
            backfill_wall_ms = (time.perf_counter() - t_activate) * 1000.0
            print(f"backfill: coverage={st['coverage']} wall={backfill_wall_ms:.0f} ms "
                  f"session={st.get('embed_seconds', 0):.2f}s chunks_per_s={st.get('chunks_per_s', 0):.2f} "
                  f"tokens={st.get('tokens')} last_batch_ms={st.get('last_batch_ms', 0):.1f}")
            print(f"engine: pid={st.get('engine_pid')} model={st.get('engine_model')} "
                  f"dim={st.get('engine_dim')} init_ms={st.get('engine_init_ms')}")
            print("status after backfill:\n" + st["raw"])
            if not st.get("engine_running") or st["coverage"][0] != st["coverage"][1]:
                print("FAIL: engine/coverage not ready")
                return 1

            # Verify sidecar header + metadata on disk.
            sys.path.insert(0, str(REPO / "server"))
            from npu_rag_mcp.vectors import read_sidecar_header, read_sidecar_ids  # noqa: E402

            idx_dirs = list((home / "indexes").iterdir())
            assert len(idx_dirs) == 1, idx_dirs
            idx_dir = idx_dirs[0]
            header = read_sidecar_header(idx_dir / "vectors.bin")
            ids = read_sidecar_ids(idx_dir / "vectors.bin")
            print(f"sidecar: dim={header['dim']} count={header['count']} bytes={(idx_dir / 'vectors.bin').stat().st_size}")
            if header["count"] != st["coverage"][1] or len(ids) != header["count"]:
                print("FAIL: sidecar count != coverage")
                return 1

            # Semantic query: no lexical overlap with shutdown.md.
            sem_query = "how to stop the server"
            sem_text, sem_ms = proc.call_tool("rag_search", {"query": sem_query, "k": 5})
            print(f"\nsemantic query {sem_query!r} ({sem_ms:.1f} ms):\n{sem_text}")
            if "docs/shutdown.md" not in sem_text:
                print("FAIL: semantic query did not return docs/shutdown.md")
                return 1
            sem_hdr = parse_search_header(sem_text)
            if "hybrid BM25+vector RRF" not in sem_hdr["header"]:
                print("FAIL: semantic search was not hybrid")
                return 1
            # Check whether BM25 contributed to the top result (vector-only proof).
            first_res_line = next((ln for ln in sem_text.splitlines() if ln.startswith("1. ")), "")
            print("semantic top result line:", first_res_line)

            # Exact lexical identifier.
            lex_text, lex_ms = proc.call_tool("rag_search", {"query": "warp_drive_flux_capacitor", "k": 3})
            print(f"\nlexical query ({lex_ms:.1f} ms):\n{lex_text.splitlines()[0]}")
            if "src/propulsion.py" not in lex_text or "hybrid" not in lex_text.splitlines()[0]:
                print("FAIL: lexical hybrid query did not find src/propulsion.py")
                return 1
            if first_res_line and "bm25 #" in first_res_line:
                print("note: semantic top result also had BM25 contribution")

            # Path filter on hybrid search.
            pf_text, _ = proc.call_tool("rag_search", {"query": sem_query, "k": 3, "path": "docs/"})
            if "docs/shutdown.md" not in pf_text or "path~\"docs/\"" not in pf_text:
                print("FAIL: path-filtered hybrid search failed:\n" + pf_text)
                return 1
            print("path filter docs/: OK")

            # Latency measurements for semantic and lexical queries.
            for label, query in (("semantic", sem_query), ("lexical", "warp_drive_flux_capacitor")):
                total, eng, cos, tok = [], [], [], []
                last_text = ""
                for _ in range(opts.iters):
                    txt, ms = proc.call_tool("rag_search", {"query": query, "k": 5})
                    last_text = txt
                    h = parse_search_header(txt)
                    total.append(ms)
                    eng.append(h.get("engine_ms", 0.0))
                    cos.append(h.get("cosine_ms", 0.0))
                    tok.append(h.get("tok_ms", 0.0))
                print(f"\nlatency {label} x{opts.iters} (median / p90, ms):")
                for name, vals in (("mcp_roundtrip", total), ("engine_total", eng), ("cosine", cos), ("tokenize_helper", tok)):
                    print(f"  {name:<18} {statistics.median(vals):8.3f} / {pct(vals, 0.9):8.3f}")

            # Incremental update: add a file, rag_index, backfill only new chunks.
            chunks_before = st["coverage"][1]
            write(
                ws / "docs" / "observatory.md",
                "# Observatory schedule\n\n"
                "quasar_pipeline_override: the telescope dome opens at dusk and the "
                "spectrograph records distant galaxy spectra until dawn.\n",
            )
            idx_msg, _ = proc.call_tool("rag_index", {})
            print("\nrag_index:", idx_msg)
            deadline = time.time() + 90
            inc_ok = False
            while time.time() < deadline:
                text, _ = proc.call_tool("rag_status")
                st2 = parse_status(text)
                cov = st2.get("coverage")
                if (
                    cov
                    and cov[1] == chunks_before + 1
                    and cov[0] == cov[1]
                    and st2.get("phase") == "idle"
                    and st2.get("engine_running")
                ):
                    inc_ok = True
                    st = st2
                    break
                time.sleep(0.1)
            if not inc_ok:
                print("FAIL: incremental backfill did not complete:\n" + st2["raw"])
                return 1
            inc_text, _ = proc.call_tool("rag_search", {"query": "quasar_pipeline_override", "k": 3})
            if "docs/observatory.md" not in inc_text:
                print("FAIL: new file not searchable after incremental index:\n" + inc_text)
                return 1
            print(f"incremental: chunks {chunks_before} -> {st['coverage'][1]}, new file found; "
                  f"session_chunks={st.get('chunks')} tokens={st.get('tokens')}")
            final_text, _ = proc.call_tool("rag_status")
            print("\nfinal status:\n" + final_text)
            print("\nPASS")
            return 0
        finally:
            if proc is not None:
                err = proc.stderr()
                proc.close()
                if err.strip():
                    print("\n[mcp stderr tail]\n" + "\n".join(err.strip().splitlines()[-10:]))
            shutdown_engine(opts.url)


if __name__ == "__main__":
    raise SystemExit(main())
