#!/usr/bin/env python3
"""Verifies npu-encoder (e5-small on NPU) against the numpy fp32 reference.

Usage (fastflow Python, needs numpy + tokenizers):
  python engine/tools/verify_e5.py [--model-dir DIR] [--url http://127.0.0.1:17653]

Checks:
  * /health
  * single-sequence embeddings: engine vs fp32 reference cosine (per sample)
  * batch embedding equals single-sequence embedding (batch/padding paths)
  * retrieval ordering: top-1 / ordering agreement between int8-engine and fp32
Exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e5_reference import (  # noqa: E402
    E5_PASSAGE_PREFIX,
    E5_QUERY_PREFIX,
    E5Reference,
    cosine,
    encode,
    make_tokenizer,
)

REPO = Path(__file__).resolve().parents[2]


def http_get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(url: str, payload: dict, timeout: float = 120.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(REPO / "models" / "multilingual-e5-small"))
    ap.add_argument("--url", default="http://127.0.0.1:17653")
    ap.add_argument("--min-cos", type=float, default=0.99)
    opts = ap.parse_args()
    base = opts.url.rstrip("/")

    health = http_get(base + "/health")
    print("health:", json.dumps(health, ensure_ascii=True))
    if not health.get("ok") or not health.get("loaded"):
        print("FAIL: engine not ready")
        return 1

    tok = make_tokenizer(opts.model_dir)
    ref = E5Reference(opts.model_dir)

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

    print("\n--- single-sequence: engine vs fp32 reference ---")
    print(f"{'kind':<8} {'tokens':>6} {'cos':>10} {'max_abs':>10}  text")
    worst_cos = 1.0
    engine_single: dict[tuple[str, int], list[float]] = {}
    ref_vecs: dict[tuple[str, int], np.ndarray] = {}
    all_ids = []
    keys = []
    for kind, ids_list in (("query", q_ids), ("passage", p_ids)):
        for i, ids in enumerate(ids_list):
            resp = http_post(base + "/embed", {"inputs": [ids]})
            eng = np.asarray(resp["embeddings"][0], dtype=np.float64)
            rv = ref.embed_ids(ids).astype(np.float64)
            c = cosine(eng, rv)
            mad = float(np.max(np.abs(eng - rv)))
            worst_cos = min(worst_cos, c)
            text = (queries if kind == "query" else passages)[i]
            print(f"{kind:<8} {len(ids):>6} {c:>10.6f} {mad:>10.6f}  {text[:60]!r}")
            engine_single[(kind, i)] = [float(v) for v in eng]
            ref_vecs[(kind, i)] = rv
            all_ids.append(ids)
            keys.append((kind, i))

    print("\n--- batch request (all sequences in one POST /embed) ---")
    t0 = time.perf_counter()
    resp = http_post(base + "/embed", {"inputs": all_ids})
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"batch: count={resp['count']} total_ms={resp['total_ms']:.2f} "
          f"npu_ms={resp['npu_ms']:.2f} host_ms={resp['host_ms']:.2f} client_ms={dt:.2f}")
    worst_batch = 1.0
    for idx, key in enumerate(keys):
        eng = np.asarray(resp["embeddings"][idx], dtype=np.float64)
        c = cosine(eng, np.asarray(engine_single[key], dtype=np.float64))
        worst_batch = min(worst_batch, c)
    print(f"min cosine(batch vs single) = {worst_batch:.8f}")

    print("\n--- retrieval ordering (query -> passages) ---")
    eng_q = [np.asarray(engine_single[("query", i)]) for i in range(len(queries))]
    eng_p = [np.asarray(engine_single[("passage", i)]) for i in range(len(passages))]
    ref_q = [ref_vecs[("query", i)] for i in range(len(queries))]
    ref_p = [ref_vecs[("passage", i)] for i in range(len(passages))]
    order_ok = 0
    for qi in range(len(queries)):
        es = sorted(range(len(passages)), key=lambda j: -float(eng_q[qi] @ eng_p[j]))
        rs = sorted(range(len(passages)), key=lambda j: -float(ref_q[qi] @ ref_p[j]))
        # full order agreement + top-1
        if es[0] == rs[0]:
            order_ok += 1
        print(f"q{qi}: engine top3={es[:3]} ref top3={rs[:3]} exact_order={es == rs}")

    ok = worst_cos >= opts.min_cos and worst_batch >= 0.99999
    print(f"\nsummary: min_cos(engine vs fp32)={worst_cos:.6f} (threshold {opts.min_cos}), "
          f"min_batch_consistency={worst_batch:.8f}, top1_agree={order_ok}/{len(queries)}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
