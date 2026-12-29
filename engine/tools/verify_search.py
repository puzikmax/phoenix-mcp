#!/usr/bin/env python3
"""Verifies npu-encoder POST /search (AVX2+F16C cosine over mmapped sidecar)
against a numpy fp32 reference and measures /search latency.

Usage (fastflow Python, needs numpy + tokenizers):
  python engine/tools/verify_search.py [--url http://127.0.0.1:17653]
      [--model-dir DIR] [--vectors 2000] [--iters 20] [--k 10]

Checks:
  * /search top-k ids/order vs numpy fp32 cosine on the same fp16 rows
  * score difference between C++ AVX2+F16C dot and numpy fp32 dot
  * error handling (missing sidecar, wrong dim, truncated file, empty sidecar)
  * timing: client wall, total_ms, embed_ms, npu_ms, search_ms (median/p90)
Exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from npu_rag_mcp.vectors import HEADER_SIZE, MAGIC, VERSION, pack_fp16  # noqa: E402
from qwen3_reference import QWEN3_QUERY_PREFIX, encode as qwen_encode, make_tokenizer as qwen_tok  # noqa: E402
from e5_reference import E5_QUERY_PREFIX, encode as e5_encode, make_tokenizer as e5_tok  # noqa: E402


def http_get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(url: str, payload: dict, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"ok": False, "error": body}


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def write_sidecar(path: Path, dim: int, ids: list[int], mat: np.ndarray) -> None:
    count = len(ids)
    header = struct.pack("<8sIIIIQ", MAGIC, VERSION, dim, count, 0, 0)
    with open(path, "wb") as f:
        f.write(header)
        for row in mat.astype(np.float16):
            f.write(pack_fp16([float(x) for x in row]))
        if count:
            f.write(struct.pack(f"<{count}q", *ids))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:17653")
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--vectors", type=int, default=2000)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--k", type=int, default=10)
    opts = ap.parse_args()
    base = opts.url.rstrip("/")
    if opts.iters < 3:
        print("--iters must be >= 3")
        return 2

    health = http_get(base + "/health")
    print("health:", json.dumps(health, ensure_ascii=True))
    if not health.get("ok") or not health.get("loaded"):
        print("FAIL: engine not ready")
        return 1
    arch = health.get("arch")
    dim = int(health["dim"])
    if opts.model_dir:
        model_dir = Path(opts.model_dir)
    elif arch == "qwen3":
        model_dir = REPO / "models" / "Qwen3-Embedding-0.6B"
    else:
        model_dir = REPO / "models" / "multilingual-e5-small"

    query = "how does the NPU accelerate int8 matrix multiplication?"
    if arch == "qwen3":
        tok = qwen_tok(model_dir)
        q_ids = qwen_encode(tok, QWEN3_QUERY_PREFIX + query)
    else:
        tok = e5_tok(model_dir)
        q_ids = e5_encode(tok, E5_QUERY_PREFIX + query)
    print(f"arch={arch} dim={dim} query_ids={len(q_ids)}")

    # Query embedding from the engine (for the numpy reference dot product).
    st, emb = http_post(base + "/embed", {"inputs": [q_ids]})
    if st != 200 or not emb.get("ok"):
        print("FAIL: /embed query failed:", st, emb)
        return 1
    qvec = np.asarray(emb["embeddings"][0], dtype=np.float32)

    rng = np.random.default_rng(42)
    mat = rng.normal(size=(opts.vectors, dim)).astype(np.float32)
    mat /= np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-12)
    # Make row 17 nearly aligned with the query to exercise score ordering.
    mat[7] = qvec / max(float(np.linalg.norm(qvec)), 1e-12)
    ids = [1000 + i for i in range(opts.vectors)]

    with tempfile.TemporaryDirectory() as td:
        sidecar = Path(td) / "vectors.bin"
        write_sidecar(sidecar, dim, ids, mat)

        # Numpy fp32 reference on the exact fp16-quantized matrix.
        rows_f16 = mat.astype(np.float16).astype(np.float32)
        ref_scores = rows_f16 @ qvec.astype(np.float32)
        ref_order = np.argsort(-ref_scores, kind="stable")[: opts.k]
        ref_ids = [ids[int(i)] for i in ref_order]
        ref_top_scores = [float(ref_scores[int(i)]) for i in ref_order]

        st, resp = http_post(base + "/search", {"sidecar": str(sidecar), "query_input_ids": q_ids, "k": opts.k})
        print("search status:", st)
        if st != 200 or not resp.get("ok"):
            print("FAIL: /search failed:", resp)
            return 1
        got = resp["results"]
        got_ids = [int(r["id"]) for r in got]
        got_scores = [float(r["score"]) for r in got]
        max_diff = max(abs(a - b) for a, b in zip(got_scores, ref_top_scores)) if got else 0.0
        order_ok = got_ids == ref_ids
        print(f"top-{opts.k}: order_match={order_ok} max_score_diff={max_diff:.7f}")
        print("engine top5:", list(zip(got_ids[:5], [round(s, 5) for s in got_scores[:5]])))
        print("ref    top5:", list(zip(ref_ids[:5], [round(s, 5) for s in ref_top_scores[:5]])))
        if not order_ok or max_diff > 1e-4:
            print("FAIL: /search differs from numpy reference")
            return 1
        if resp.get("count") != opts.vectors or resp.get("dim") != dim:
            print("FAIL: bad count/dim in response")
            return 1

        # Error handling checks.
        st_missing, r_missing = http_post(base + "/search", {
            "sidecar": str(Path(td) / "nope.bin"), "query_input_ids": q_ids, "k": 3})
        assert st_missing == 404 and not r_missing.get("ok"), (st_missing, r_missing)
        bad_dim = Path(td) / "bad_dim.bin"
        write_sidecar(bad_dim, dim + 1, [1, 2], np.zeros((2, dim + 1), dtype=np.float32))
        st_dim, r_dim = http_post(base + "/search", {
            "sidecar": str(bad_dim), "query_input_ids": q_ids, "k": 3})
        assert st_dim == 400 and not r_dim.get("ok"), (st_dim, r_dim)
        trunc = Path(td) / "trunc.bin"
        trunc.write_bytes(sidecar.read_bytes()[: sidecar.stat().st_size - 3])
        st_tr, r_tr = http_post(base + "/search", {
            "sidecar": str(trunc), "query_input_ids": q_ids, "k": 3})
        assert st_tr == 400 and not r_tr.get("ok"), (st_tr, r_tr)
        empty = Path(td) / "empty.bin"
        write_sidecar(empty, dim, [], np.zeros((0, dim), dtype=np.float32))
        st_e, r_e = http_post(base + "/search", {
            "sidecar": str(empty), "query_input_ids": q_ids, "k": 3})
        assert st_e == 200 and r_e.get("ok") and r_e["results"] == [] and r_e["count"] == 0, (st_e, r_e)
        st_badk, r_badk = http_post(base + "/search", {
            "sidecar": str(sidecar), "query_input_ids": q_ids, "k": 0})
        assert st_badk == 400 and not r_badk.get("ok"), (st_badk, r_badk)
        st_badk_hi, r_badk_hi = http_post(base + "/search", {
            "sidecar": str(sidecar), "query_input_ids": q_ids, "k": 257})
        assert st_badk_hi == 400 and not r_badk_hi.get("ok"), (st_badk_hi, r_badk_hi)
        st_badq, r_badq = http_post(base + "/search", {
            "sidecar": str(sidecar), "query_input_ids": [], "k": 3})
        assert st_badq == 400 and not r_badq.get("ok"), (st_badq, r_badq)
        print("error handling: missing=404 wrong_dim=400 truncated=400 empty=200 k=0:400 k=257:400 q=[]:400 OK")

        # Timing: warmup 3, iters N; /search embeds the query each time.
        for _ in range(3):
            http_post(base + "/search", {"sidecar": str(sidecar), "query_input_ids": q_ids, "k": opts.k})
        client, total, embed_t, npu_t, search_t = [], [], [], [], []
        for _ in range(opts.iters):
            t0 = time.perf_counter()
            st, r = http_post(base + "/search", {"sidecar": str(sidecar), "query_input_ids": q_ids, "k": opts.k})
            client.append((time.perf_counter() - t0) * 1000.0)
            assert st == 200 and r.get("ok")
            total.append(float(r["total_ms"]))
            embed_t.append(float(r["embed_ms"]))
            npu_t.append(float(r["npu_ms"]))
            search_t.append(float(r["search_ms"]))
        print(f"\niters={opts.iters} vectors={opts.vectors} k={opts.k} (median / p90, ms):")
        for name, vals in (("client", client), ("total", total), ("embed", embed_t),
                           ("npu", npu_t), ("search(mm+cosine)", search_t)):
            print(f"  {name:<18} {statistics.median(vals):8.3f} / {pct(vals, 0.9):8.3f}")
        print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
