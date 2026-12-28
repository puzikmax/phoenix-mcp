#!/usr/bin/env python3
"""Benchmarks npu-encoder /rerank latency over HTTP (Qwen3-Reranker-0.6B).

Usage (fastflow Python; the daemon must already be running with --reranker-dir):
  python engine/tools/bench_rerank_http.py [--url http://127.0.0.1:17654]
      [--iters 3] [--warmup 1]

Sequences are synthetic token-id arrays of the requested lengths (ids in vocab;
rerank content does not affect kernel/host cost). The daemon packs consecutive
sequences greedily while R + L <= 512 into an M variant in {64,256,512}. The
`packs` column shows the resulting groups so the effect of sequence length on
M=512 occupancy is explicit. Reports median / p90 (nearest-rank) over --iters
requests for client wall, server total_ms, npu_ms and host_ms. All timings are
for the shared single-context Qwen3 daemon (embedding + reranker, 28 layers,
tile 64x64x32, 12 modes, int8 weights/activations).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def http_post(url: str, payload: dict, timeout: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def packing(seqs: list[list[int]]) -> str:
    """"Mirrors the daemon's greedy consecutive packing into M variants."""
    counts: dict[int, int] = {}
    i = 0
    while i < len(seqs):
        j = i
        r = 0
        while j < len(seqs) and r + len(seqs[j]) <= 512:
            r += len(seqs[j])
            j += 1
        m = 64 if r <= 64 else 256 if r <= 256 else 512
        counts[m] = counts.get(m, 0) + 1
        i = j
    return "+".join(f"{n}xM{m}" for m, n in sorted(counts.items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:17654")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    opts = ap.parse_args()
    if opts.iters < 3:
        print("--iters must be >= 3")
        return 2
    base = opts.url.rstrip("/")

    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    rr = health.get("reranker")
    if not health.get("ok") or not health.get("loaded"):
        print("engine not ready:", health)
        return 1
    if not isinstance(rr, dict) or not rr.get("loaded"):
        print("reranker not loaded (start daemon with --reranker-dir):", health)
        return 1
    print(
        f"health: embed={health.get('model')} shared_ctx={health.get('arch') == 'qwen3' and health.get('npu_contexts') == 1} "
        f"npu_contexts={health.get('npu_contexts')} reranker={rr.get('model')} "
        f"modes={rr.get('modes')} max_pos={rr.get('max_pos')} init_ms={rr.get('init_ms')}"
    )

    cases = [
        (1, 128),
        (1, 256),
        (1, 512),
        (4, 256),
        (4, 512),
        (20, 128),
        (20, 256),
        (20, 280),
        (20, 384),
        (20, 512),
    ]
    print(
        f"\niters={opts.iters} warmup={opts.warmup}; median / p90 in ms "
        "(nearest-rank; client = HTTP round trip, server fields from /rerank reply)"
    )
    header = (
        f"{'case':<10} {'packs':<14} {'tokens':>6} "
        f"{'client med/p90':>17} {'total med/p90':>17} "
        f"{'npu med/p90':>15} {'host med/p90':>15}"
    )
    print(header)
    for count, length in cases:
        seqs = [[100] * length for _ in range(count)]
        payload = {"inputs": seqs}
        for _ in range(opts.warmup):
            http_post(base + "/rerank", payload)
        client, total, npu, host = [], [], [], []
        for _ in range(opts.iters):
            t0 = time.perf_counter()
            resp = http_post(base + "/rerank", payload)
            client.append((time.perf_counter() - t0) * 1000.0)
            total.append(float(resp["total_ms"]))
            npu.append(float(resp["npu_ms"]))
            host.append(float(resp["host_ms"]))

        def fmt(v: list[float]) -> str:
            return f"{statistics.median(v):.1f}/{pct(v, 0.9):.1f}"

        print(
            f"{count:>2}x{length:<5} {packing(seqs):<14} {count * length:>6} "
            f"{fmt(client):>17} {fmt(total):>17} {fmt(npu):>15} {fmt(host):>15}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
