#!/usr/bin/env python3
"""Benchmarks npu-encoder /embed latency over HTTP against the e5-small model.

Usage (fastflow Python, needs numpy + tokenizers):
  python engine/tools/bench_e5_http.py [--url http://127.0.0.1:17653]
      [--iters 20] [--warmup 3] [--model-dir DIR]

Reports median + p90 (nearest-rank) over --iters requests for:
  * single query / passage / long passage (M=64 / M=256 variants)
  * a 10-sequence mixed batch packed by the daemon into M=512 groups
Separately: client wall (HTTP round trip), server total_ms, npu_ms, host_ms.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e5_reference import E5_PASSAGE_PREFIX, E5_QUERY_PREFIX, encode, make_tokenizer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def http_post(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pct(v: list[float], p: float) -> float:
    s = sorted(v)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:17653")
    ap.add_argument("--model-dir", default=str(REPO / "models" / "multilingual-e5-small"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    opts = ap.parse_args()
    if opts.iters < 3:
        print("--iters must be >= 3")
        return 2
    base = opts.url.rstrip("/")

    with urllib.request.urlopen(base + "/health", timeout=5) as r:
        health = json.loads(r.read().decode("utf-8"))
    if not health.get("ok") or not health.get("loaded"):
        print("engine not ready:", health)
        return 1
    print(
        f"health: model={health['model']} contexts={health['contexts']} "
        f"instr_streams={health['instr_streams']} init_ms={health['init_ms']}"
    )

    tok = make_tokenizer(opts.model_dir)
    long_txt = (
        "The quick brown fox jumps over the lazy dog. " * 6
        + "Матричное умножение на NPU использует int8 тайлы и инструкции MMUL. " * 4
    )
    queries = [
        "what is the capital of France?",
        "как ускорить матричное умножение на NPU?",
        "python function to read a binary file",
    ]
    passages = [
        "Paris is the capital of France and its largest city, located on the Seine.",
        "Батчевый int8 GEMM на AIE2: тайл 64x64x32, двойная буферизация, 16 ядер.",
        "def load_model(path):\n    with open(path, 'rb') as f:\n        return f.read()",
        "Berlin is the capital and largest city of Germany, on the Spree river.",
        "npu-encoder это локальный HTTP демон для энкодеров на Phoenix NPU.",
        "A binary file is read with open(path, 'rb') and f.read() in Python.",
        long_txt,
    ]
    q_ids = [encode(tok, E5_QUERY_PREFIX + t) for t in queries]
    p_ids = [encode(tok, E5_PASSAGE_PREFIX + t) for t in passages]
    batch = q_ids + p_ids

    cases = [
        ("single query (12 tok)", [q_ids[0]]),
        ("single passage (36 tok)", [p_ids[1]]),
        ("single long (167 tok)", [p_ids[6]]),
        ("batch 10 mixed (M=512 groups)", batch),
    ]

    print(
        f"\niters={opts.iters} warmup={opts.warmup}; median / p90 in ms "
        "(nearest-rank; client = HTTP round trip, server fields from /embed reply)"
    )
    print(
        f"{'case':<32} {'client med/p90':>17} {'total med/p90':>17} "
        f"{'npu med/p90':>15} {'host med/p90':>15}"
    )
    for name, inputs in cases:
        payload = {"inputs": inputs}
        for _ in range(opts.warmup):
            http_post(base + "/embed", payload)
        client, total, npu, host = [], [], [], []
        for _ in range(opts.iters):
            t0 = time.perf_counter()
            resp = http_post(base + "/embed", payload)
            client.append((time.perf_counter() - t0) * 1000.0)
            total.append(float(resp["total_ms"]))
            npu.append(float(resp["npu_ms"]))
            host.append(float(resp["host_ms"]))

        def fmt(v: list[float]) -> str:
            return f"{statistics.median(v):.2f}/{pct(v, 0.9):.2f}"

        print(
            f"{name:<32} {fmt(client):>17} {fmt(total):>17} {fmt(npu):>15} {fmt(host):>15}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
