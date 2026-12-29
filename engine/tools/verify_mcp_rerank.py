#!/usr/bin/env python3
"""Live end-to-end check of npu-rag-mcp hybrid search + Qwen3 rerank (Stage 2.5).

Spawns the real MCP stdio server with an isolated temp NPU_RAG_HOME and a
16-document fixture workspace, auto-starts npu-encoder with the Qwen3 embedding
model AND Qwen3-Reranker-0.6B (shared single NPU context), verifies:
  * MCP startup latency (< 2 s; engine/reranker load is lazy/in the daemon)
  * rag_status reports reranker config and loaded shared context
  * background embedding backfill
  * rag_search hybrid → RRF → rerank ordering, tags, header timing and top-k
  * path filter preserved through rerank
  * live fallback to hybrid RRF when reranker model dir is missing
  * hybrid-only latency comparison (NPU_RAG_RERANK=0)
  * latency breakdown: embed / BM25 / vector cosine / rerank (tok, NPU, host)
Then shuts the daemon down and cleans up.

Usage (fastflow Python):
  python engine/tools/verify_mcp_rerank.py [--model qwen3-embedding-0.6b]
      [--url http://127.0.0.1:17653] [--iters 5]
Exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import os
import re
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_mcp_hybrid import (  # noqa: E402
    REPO,
    McpProc,
    http_health,
    parse_search_header,
    parse_status,
    pct,
    shutdown_engine,
    write,
)


def make_fixture(ws: Path) -> None:
    write(
        ws / "docs" / "shutdown.md",
        "# Graceful daemon termination\n\n"
        "To stop the background server cleanly, send a POST /shutdown request to its "
        "control port. The daemon releases every accelerator hardware context, flushes "
        "open log files and exits with status zero. Do not kill the process with Task "
        "Manager because NPU resources may stay busy until the driver times out.\n",
    )
    write(
        ws / "docs" / "solar.md",
        "# Rooftop solar arrays\n\n"
        "Photovoltaic panels convert sunlight directly into electricity. String inverters "
        "track the maximum power point and export surplus energy to the utility grid. "
        "Battery banks store midday production for evening demand.\n",
    )
    write(
        ws / "docs" / "gardening.md",
        "# Kitchen garden\n\n"
        "Water tomato and basil seedlings in the morning, mulch the soil to retain "
        "moisture, and prune lower leaves to improve airflow. Rotate legumes next season "
        "to replenish nitrogen.\n",
    )
    write(
        ws / "docs" / "backups.md",
        "# Database snapshots\n\n"
        "SQLite write-ahead logging allows consistent online snapshots. Copy the main "
        "database file and checkpoint the WAL before restoring an archive. Keep three "
        "generations of encrypted offsite backups and test restores quarterly.\n",
    )
    write(
        ws / "docs" / "accounts.md",
        "# Quarterly invoices\n\n"
        "Finance prepares value-added tax invoices, reconciles accounts payable and "
        "reviews the ledger with external auditors every quarter. Outstanding receivables "
        "older than ninety days are escalated to the collections team.\n",
    )
    write(
        ws / "docs" / "npu_kernels.md",
        "# AIE2 matrix tiles\n\n"
        "The int8 GEMM overlay uses 64x64x32 tiles, double buffering and one hardware "
        "context with twelve per-mode instruction streams for transformer encoder layers. "
        "Each kernel launch selects its instruction buffer by M variant without switching "
        "hardware contexts.\n",
    )
    write(
        ws / "docs" / "weather.md",
        "# Mountain weather\n\n"
        "Snowfall accumulates above the tree line while valley winds bring cold air and "
        "morning fog before the afternoon clears. Hikers should carry layers and check "
        "avalanche forecasts.\n",
    )
    write(
        ws / "docs" / "trains.md",
        "# Night sleeper trains\n\n"
        "Couchette carriages carry passengers between cities overnight; reservations open "
        "ninety days before departure. Bring a bottle of water and a padlock for the "
        "luggage rack.\n",
    )
    write(
        ws / "docs" / "reranking.md",
        "# Cross-encoder reranking\n\n"
        "A cross-encoder scores each query-document pair jointly, producing a yes or no "
        "logit at the last token. Ranking by sigmoid(yes - no) refines a candidate list "
        "returned by cheaper retrieval. The model runs on the NPU with int8 weights and a "
        "template wrapper around instruction, query and document.\n",
    )
    write(
        ws / "docs" / "tls.md",
        "# TLS certificates\n\n"
        "The reverse proxy terminates HTTPS with an RSA or ECDSA certificate chain. Renew "
        "certificates thirty days before expiry and reload the proxy configuration "
        "gracefully.\n",
    )
    write(
        ws / "docs" / "coffee.md",
        "# Espresso brewing\n\n"
        "Grind roasted beans fine, dose eighteen grams into the basket, tamp level and "
        "extract for about thirty seconds at nine bar. Adjust the grind if the shot runs "
        "sour or bitter.\n",
    )
    write(
        ws / "docs" / "compost.md",
        "# Composting leaves\n\n"
        "Layer dry brown leaves with green kitchen scraps, keep the pile moist and turn it "
        "every three weeks. Finished compost feeds vegetable beds in spring.\n",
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
        "    \"\"\"Write binary rows to a temporary file and atomically replace the target.\"\"\"\n"
        "    tmp = path + '.tmp'\n"
        "    with open(tmp, 'wb') as f:\n"
        "        for row in rows:\n"
        "            f.write(row)\n"
        "    os.replace(tmp, path)\n",
    )
    write(
        ws / "src" / "search_rank.py",
        "def rrf_fuse(bm25_results, vector_hits, k, rrf_k=60):\n"
        "    \"\"\"Reciprocal rank fusion of lexical and semantic candidate lists.\"\"\"\n"
        "    scores = {}\n"
        "    for results in (bm25_results, vector_hits):\n"
        "        for rank, item in enumerate(results, 1):\n"
        "            scores[item['id']] = scores.get(item['id'], 0.0) + 1.0 / (rrf_k + rank)\n"
        "    return sorted(scores, key=scores.get, reverse=True)[:k]\n",
    )
    write(
        ws / "src" / "tokenizer.py",
        "def truncate_sequence(ids, max_tokens):\n"
        "    \"\"\"Cut a token sequence to the model context budget.\"\"\"\n"
        "    if len(ids) <= max_tokens:\n"
        "        return ids\n"
        "    return ids[:max_tokens]\n",
    )


def parse_rerank_fields(header: str) -> dict:
    out: dict = {"header": header}
    m = re.search(
        r"rerank (\S+) (\d+)(?:/(\d+))?→(\d+) (?:\(early\) )?\[tok ([0-9.]+)ms, "
        r"engine ([0-9.]+)ms, npu ([0-9.]+)ms(?:, host ([0-9.]+)ms)?\]",
        header,
    )
    if m:
        out.update(
            {
                "rerank_model": m.group(1),
                "rerank_pool": int(m.group(3) or m.group(2)),
                "rerank_kept": int(m.group(4)),
                "rerank_tok_ms": float(m.group(5)),
                "rerank_engine_ms": float(m.group(6)),
                "rerank_npu_ms": float(m.group(7)),
            }
        )
        if m.group(8) is not None:
            out["rerank_host_ms"] = float(m.group(8))
    m = re.search(
        r"vectors (\d+)/(\d+) (\S+) · \[tok ([0-9.]+)ms, engine ([0-9.]+)ms, "
        r"embed ([0-9.]+)ms, cosine ([0-9.]+)ms\]",
        header,
    )
    if m:
        out.update(
            {
                "vectors": (int(m.group(1)), int(m.group(2))),
                "vector_model": m.group(3),
                "embed_tok_ms": float(m.group(4)),
                "embed_engine_ms": float(m.group(5)),
                "embed_ms": float(m.group(6)),
                "cosine_ms": float(m.group(7)),
            }
        )
    m = re.search(r"hybrid BM25\+vector RRF \((\w+)\)", header)
    if m:
        out["match"] = m.group(1)
    return out


def result_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if re.match(r"^\d+\. ", ln)]


def top_path(text: str) -> str:
    lines = result_lines(text)
    if not lines:
        return ""
    m = re.match(r"^\d+\. (.+?):\d+-\d+ ", lines[0])
    return m.group(1) if m else ""


def check_ranked_output(text: str, k: int, label: str) -> list[str]:
    lines = result_lines(text)
    if len(lines) != k:
        raise AssertionError(f"{label}: expected {k} result lines, got {len(lines)}:\n{text}")
    scores = []
    for i, ln in enumerate(lines, 1):
        m = re.search(r"score=([0-9.]+)", ln)
        if not m:
            raise AssertionError(f"{label}: no score in line: {ln}")
        scores.append(float(m.group(1)))
        if f"rr #{i}" not in ln:
            raise AssertionError(f"{label}: result {i} missing rr #{i}: {ln}")
        if "rrf #" not in ln:
            raise AssertionError(f"{label}: result {i} missing rrf #: {ln}")
    if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
        raise AssertionError(f"{label}: rerank scores not descending: {scores}")
    return lines


def measure(proc: McpProc, query: str, k: int, iters: int) -> dict:
    wall: list[float] = []
    fields: dict[str, list[float]] = {}
    last_text = ""
    for _ in range(iters):
        txt, ms = proc.call_tool("rag_search", {"query": query, "k": k}, timeout=180.0)
        last_text = txt
        hdr = parse_rerank_fields(txt.splitlines()[0])
        wall.append(ms)
        for key in (
            "rerank_tok_ms",
            "rerank_engine_ms",
            "rerank_npu_ms",
            "rerank_host_ms",
            "embed_tok_ms",
            "embed_engine_ms",
            "embed_ms",
            "cosine_ms",
        ):
            if key in hdr:
                fields.setdefault(key, []).append(float(hdr[key]))
        if "rerank_host_ms" not in hdr and "rerank_engine_ms" in hdr and "rerank_npu_ms" in hdr:
            fields.setdefault("rerank_host_ms", []).append(
                float(hdr["rerank_engine_ms"]) - float(hdr["rerank_npu_ms"])
            )
    return {"wall": wall, "fields": fields, "text": last_text}


def print_measure(label: str, res: dict, iters: int) -> None:
    print(f"\nlatency {label} x{iters} (median / p90, ms):")
    rows = [("mcp_roundtrip", res["wall"])]
    names = {
        "embed_tok_ms": "embed_tokenize",
        "embed_ms": "embed_npu_gemm",
        "embed_engine_ms": "embed_engine_total",
        "cosine_ms": "vector_cosine",
        "rerank_tok_ms": "rerank_tokenize",
        "rerank_engine_ms": "rerank_engine_total",
        "rerank_npu_ms": "rerank_npu",
        "rerank_host_ms": "rerank_host",
    }
    for key, name in names.items():
        vals = res["fields"].get(key)
        if vals:
            rows.append((name, vals))
    for name, vals in rows:
        print(f"  {name:<20} {statistics.median(vals):9.3f} / {pct(vals, 0.9):9.3f}")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-embedding-0.6b")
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
        ws, home = base / "ws", base / "home"
        ws.mkdir()
        make_fixture(ws)
        proc = None
        proc_off = None
        proc_fb = None
        try:
            t_spawn = time.perf_counter()
            proc = McpProc(
                ws, home, opts.model, opts.url, env_overrides={"NPU_RAG_RERANK": "1"}
            )
            init = proc.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "verify-mcp-rerank", "version": "0"},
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
            if "rerank" not in init["result"].get("instructions", "").lower():
                print("FAIL: initialize instructions do not mention rerank")
                return 1

            t_activate = time.perf_counter()
            st_text, _ = proc.call_tool("rag_status")
            deadline = time.time() + 180
            st = parse_status(st_text)
            while time.time() < deadline:
                text, _ = proc.call_tool("rag_status")
                st = parse_status(text)
                cov = st.get("coverage")
                if (
                    cov
                    and cov[0] == cov[1]
                    and cov[1] > 0
                    and st.get("phase") == "idle"
                    and st.get("engine_running")
                    and "rerank_engine: loaded" in text
                ):
                    break
                time.sleep(0.2)
            else:
                print("FAIL: backfill / engine+reranker start timeout; last status:\n" + st["raw"])
                return 1
            backfill_wall_ms = (time.perf_counter() - t_activate) * 1000.0
            print(
                f"backfill: coverage={st['coverage']} wall={backfill_wall_ms:.0f} ms "
                f"embed={st.get('embed_seconds', 0):.2f}s chunks/s={st.get('chunks_per_s', 0):.2f} "
                f"tokens={st.get('tokens')} last_batch_ms={st.get('last_batch_ms', 0):.1f}"
            )
            print("status after backfill:\n" + st["raw"])
            if st["coverage"] != (16, 16):
                print("FAIL: expected 16/16 coverage")
                return 1
            status_text = st["raw"]
            if "rerank: enabled · model=Qwen3-Reranker-0.6B · top=20 · max_tokens=512" not in status_text:
                print("FAIL: rag_status rerank config line missing")
                return 1
            if "rerank_engine: loaded" not in status_text or "shared_context=True" not in status_text:
                print("FAIL: rag_status rerank_engine shared context line missing")
                return 1
            if "contexts=1" not in status_text:
                print("FAIL: expected one shared NPU context")
                return 1
            print("status rerank/shared-context: OK")

            # Query checks: (query, expected path, k, strict_top1).
            checks = [
                (
                    "How do I shut down the background daemon cleanly so NPU resources are released?",
                    "docs/shutdown.md",
                    5,
                    True,
                ),
                (
                    "Which document explains how photovoltaic panels turn sunlight into electricity?",
                    "docs/solar.md",
                    4,
                    True,
                ),
                (
                    "Which function writes rows to a temporary file and atomically replaces the target?",
                    "src/vector_store.py",
                    4,
                    True,
                ),
                (
                    "How should TLS certificates be renewed before they expire?",
                    "docs/tls.md",
                    4,
                    True,
                ),
                ("warp_drive_flux_capacitor", "src/propulsion.py", 3, True),
            ]
            for query, expected, k, strict in checks:
                text, ms = proc.call_tool("rag_search", {"query": query, "k": k}, timeout=180.0)
                first = text.splitlines()[0]
                print(f"\nquery {query!r} -> {ms:.1f} ms\n{first}")
                hdr = parse_rerank_fields(first)
                if "hybrid BM25+vector RRF" not in first:
                    print("FAIL: not hybrid:\n" + text)
                    return 1
                if hdr.get("rerank_model") != "Qwen3-Reranker-0.6B":
                    print("FAIL: rerank header missing/wrong:\n" + text)
                    return 1
                if hdr.get("rerank_pool", 0) < k or hdr.get("rerank_kept") != k:
                    print("FAIL: unexpected rerank pool/kept counts:\n" + text)
                    return 1
                if hdr.get("rerank_pool", 0) <= 5:
                    print("FAIL: expected rerank pool > 5 candidates:\n" + text)
                    return 1
                lines = check_ranked_output(text, k, query)
                print("  top:", lines[0])
                if expected not in text:
                    print(f"FAIL: expected {expected} in results:\n" + text)
                    return 1
                if strict and top_path(text) != expected:
                    print(f"FAIL: expected top-1 {expected}, got {top_path(text)}:\n" + text)
                    return 1

            # Path filter preserved through rerank.
            pf_query = "How do I shut down the background daemon cleanly?"
            pf_text, _ = proc.call_tool(
                "rag_search", {"query": pf_query, "k": 3, "path": "docs/"}, timeout=180.0
            )
            pf_first = pf_text.splitlines()[0]
            if 'path~"docs/"' not in pf_first or "rerank Qwen3-Reranker-0.6B" not in pf_first:
                print("FAIL: path-filtered rerank header:\n" + pf_text)
                return 1
            pf_lines = check_ranked_output(pf_text, 3, "path-filter")
            if not all("docs/" in ln for ln in pf_lines):
                print("FAIL: non-docs result leaked through path filter:\n" + pf_text)
                return 1
            if "docs/shutdown.md" not in pf_text:
                print("FAIL: shutdown doc missing under path filter:\n" + pf_text)
                return 1
            print("\npath filter docs/: OK")

            # Incremental update: new file is embedded + searchable with rerank.
            write(
                ws / "docs" / "observatory.md",
                "# Observatory schedule\n\n"
                "quasar_pipeline_override: the telescope dome opens at dusk and the "
                "spectrograph records distant galaxy spectra until dawn.\n",
            )
            idx_msg, _ = proc.call_tool("rag_index", {})
            print("\nrag_index:", idx_msg)
            deadline = time.time() + 90
            while time.time() < deadline:
                text, _ = proc.call_tool("rag_status")
                st2 = parse_status(text)
                cov = st2.get("coverage")
                if cov and cov == (17, 17) and st2.get("phase") == "idle":
                    break
                time.sleep(0.1)
            else:
                print("FAIL: incremental backfill timeout:\n" + st2["raw"])
                return 1
            inc_text, _ = proc.call_tool(
                "rag_search", {"query": "quasar_pipeline_override", "k": 3}, timeout=180.0
            )
            if "docs/observatory.md" not in inc_text or "rerank Qwen3" not in inc_text.splitlines()[0]:
                print("FAIL: incremental file not found with rerank:\n" + inc_text)
                return 1
            print("incremental update: 16 -> 17 chunks, new file found (reranked)")

            # Latency: warm reranked semantic query + lexical identifier.
            sem_query = checks[0][0]
            lex_query = "warp_drive_flux_capacitor"
            proc.call_tool("rag_search", {"query": sem_query, "k": 5}, timeout=180.0)
            sem = measure(proc, sem_query, 5, opts.iters)
            print_measure("semantic+rerank", sem, opts.iters)
            lex = measure(proc, lex_query, 3, opts.iters)
            print_measure("lexical+rerank", lex, opts.iters)

            # Hybrid-only (reranker disabled) baseline on same fixture/index.
            proc_off = McpProc(
                ws, home, opts.model, opts.url, env_overrides={"NPU_RAG_RERANK": "0"}
            )
            init_off = proc_off.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "verify-mcp-rerank-off", "version": "0"},
                },
            )
            assert "result" in init_off, init_off
            proc_off.notify("notifications/initialized")
            proc_off.call_tool("rag_status")
            proc_off.call_tool("rag_search", {"query": sem_query, "k": 5}, timeout=60.0)
            off_sem = measure(proc_off, sem_query, 5, opts.iters)
            if "rerank" in off_sem["text"].splitlines()[0]:
                print("FAIL: NPU_RAG_RERANK=0 still reranked:\n" + off_sem["text"])
                return 1
            print_measure("semantic hybrid-only", off_sem, opts.iters)

            # Live fallback: reranker dir missing while the hybrid engine runs.
            missing = base / "missing-reranker"
            proc_fb = McpProc(
                ws,
                home,
                opts.model,
                opts.url,
                env_overrides={
                    "NPU_RAG_RERANK": "1",
                    "NPU_RAG_RERANKER_DIR": str(missing),
                },
            )
            init_fb = proc_fb.request(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "verify-mcp-rerank-fallback", "version": "0"},
                },
            )
            assert "result" in init_fb, init_fb
            proc_fb.notify("notifications/initialized")
            proc_fb.call_tool("rag_status")
            fb_text, _ = proc_fb.call_tool("rag_search", {"query": sem_query, "k": 3}, timeout=60.0)
            fb_first = fb_text.splitlines()[0]
            print("\nfallback header:", fb_first)
            if "hybrid BM25+vector RRF" not in fb_first:
                print("FAIL: fallback lost hybrid search:\n" + fb_text)
                return 1
            if "rerank unavailable: reranker model directory not found" not in fb_first:
                print("FAIL: fallback header missing rerank error:\n" + fb_text)
                return 1
            if "docs/shutdown.md" not in fb_text or "rr #" in fb_text:
                print("FAIL: fallback results wrong:\n" + fb_text)
                return 1
            print("fallback to hybrid RRF on missing reranker dir: OK")

            # Direct BM25 timing on the same SQLite index (in-process, warmed).
            proc.close()
            proc = None
            sys.path.insert(0, str(REPO / "server"))
            from npu_rag_mcp import config  # noqa: E402
            from npu_rag_mcp.search import query_terms  # noqa: E402
            from npu_rag_mcp.store import Store  # noqa: E402

            old_home = os.environ.get("NPU_RAG_HOME")
            os.environ["NPU_RAG_HOME"] = str(home)
            store = None
            try:
                db = config.db_path(ws)
                store = Store(db)
                terms = query_terms(sem_query)
                bm25_ms: list[float] = []
                for _ in range(max(opts.iters, 10)):
                    t0 = time.perf_counter()
                    store.search_bm25(terms, k=32, match="and")
                    bm25_ms.append((time.perf_counter() - t0) * 1000.0)
                print("\nbm25 direct (in-process):")
                print(
                    f"  bm25_query           {statistics.median(bm25_ms):9.3f} / "
                    f"{pct(bm25_ms, 0.9):9.3f}   (terms={len(terms)})"
                )
            finally:
                if store is not None:
                    store.close()
                    store = None
                if old_home is None:
                    os.environ.pop("NPU_RAG_HOME", None)
                else:
                    os.environ["NPU_RAG_HOME"] = old_home

            print("\nPASS")
            return 0
        finally:
            for p in (proc, proc_off, proc_fb):
                if p is not None:
                    err = p.stderr()
                    p.close()
                    if err.strip():
                        print("\n[mcp stderr tail]\n" + "\n".join(err.strip().splitlines()[-8:]))
            shutdown_engine(opts.url)


if __name__ == "__main__":
    raise SystemExit(main())
