#!/usr/bin/env python3
"""Verifies npu-encoder POST /rerank (Qwen3-Reranker-0.6B) against the numpy
fp32 reference (engine/tools/qwen3_reranker_reference.py).

Usage (fastflow Python, needs numpy + tokenizers):
  python engine/tools/verify_reranker.py [--url http://127.0.0.1:17654]
      [--reranker-dir DIR] [--iters 5]

Checks:
  * /health has the reranker loaded (12 modes, 1 shared Qwen3 context when the
    embedding model is Qwen3) and reports yes/no token ids 9693/2152
  * single-pair P(yes) / logit_diff engine (int8 NPU) vs fp32 reference
    (tolerance, ranking preserved)
  * batch request equals single-sequence results (deterministic packing)
  * top-1 ordering agreement on relevant/irrelevant documents incl. long
    truncation and Russian text
  * error handling (empty inputs, empty sequence, >512 tokens, bad token id)
  * timing: client wall, total_ms, npu_ms, host_ms (median/p90)
Exit code 0 if all checks pass.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_reranker_reference import (  # noqa: E402
    Qwen3RerankerReference,
)

REPO = Path(__file__).resolve().parents[2]


def http_get(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_post(url: str, payload: dict, timeout: float = 600.0) -> tuple[int, dict]:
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


def pct(values: list[float], p: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return s[idx]


def correlation(a: list[float], b: list[float]) -> float:
    ma = sum(a) / len(a)
    mb = sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va <= 0 or vb <= 0:
        return 1.0
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return cov / math.sqrt(va * vb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:17654")
    ap.add_argument("--reranker-dir",
                    default=str(REPO / "models" / "Qwen3-Reranker-0.6B"))
    ap.add_argument("--max-logit-diff", type=float, default=2.0)
    ap.add_argument("--min-corr", type=float, default=0.98)
    ap.add_argument("--min-batch-eps", type=float, default=1e-5)
    ap.add_argument("--iters", type=int, default=5)
    opts = ap.parse_args()
    base = opts.url.rstrip("/")
    if opts.iters < 3:
        print("--iters must be >= 3")
        return 2

    health = http_get(base + "/health")
    print("health:", json.dumps(health, ensure_ascii=True))
    rr = health.get("reranker")
    if not health.get("ok") or not health.get("loaded"):
        print("FAIL: engine not ready")
        return 1
    if not isinstance(rr, dict) or not rr.get("loaded"):
        print("FAIL: reranker not loaded (start daemon with --reranker-dir)")
        return 1
    if rr.get("model") != "Qwen3-Reranker-0.6B" or rr.get("arch") != "qwen3":
        print("FAIL: unexpected reranker model:", rr)
        return 1
    if rr.get("true_token_id") != 9693 or rr.get("false_token_id") != 2152:
        print("FAIL: unexpected yes/no token ids")
        return 1
    if rr.get("modes") != 12 or rr.get("m_variants") != [64, 256, 512]:
        print("FAIL: unexpected kernel modes/variants")
        return 1
    expected_contexts = 1 if health.get("arch") == "qwen3" else 2
    if health.get("npu_contexts") != expected_contexts:
        print(f"FAIL: expected npu_contexts={expected_contexts}, got {health.get('npu_contexts')}")
        return 1
    if int(rr.get("max_pos", 0)) != 512:
        print("FAIL: expected reranker max_pos=512")
        return 1

    ref = Qwen3RerankerReference(opts.reranker_dir)
    print(
        "model: Qwen3-Reranker-0.6B int8-weights/activations on NPU vs fp32 reference; "
        "max_pos=512 (prefix 39 + body<=464 + suffix 9); "
        "tiling 64x64x32, M variants {64,256,512}; verify=reference, scale=real"
    )

    queries = [
        "What is the capital of China?",
        "как ускорить матричное умножение на NPU?",
    ]
    docs = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. It gives weight "
        "to physical objects and is responsible for the movement of planets around the sun.",
        "Батчевый int8 GEMM на AIE2: тайл 64x64x32, двойная буферизация, 16 ядер.",
        "npu-encoder это локальный HTTP демон для энкодеров и реранкера на Phoenix NPU.",
        "def load_model(path):\n    with open(path, 'rb') as f:\n        return f.read()",
    ]
    pairs = [
        (queries[0], docs[0]),
        (queries[0], docs[1]),
        (queries[1], docs[2]),
        (queries[1], docs[4]),
    ]
    seqs = [ref.tokenize_pair(q, d) for q, d in pairs]
    print("pair token lengths:", [len(s) for s in seqs])

    print("\n--- single-pair: engine (int8 NPU) vs fp32 reference ---")
    print(f"{'tokens':>6} {'m':>3} {'p_engine':>10} {'p_ref':>10} {'diff_eng':>10} "
          f"{'diff_ref':>10} {'abs_diff':>9}")
    t0 = time.perf_counter()
    ref_probs, ref_diffs = ref.score_pairs(queries[0], [d for _, d in pairs[:2]])
    ref_probs += ref.score_pairs(queries[1], [d for _, d in pairs[2:]])[0]
    ref_diffs += ref.score_pairs(queries[1], [d for _, d in pairs[2:]])[1]
    print(f"reference batch time: {(time.perf_counter() - t0):.2f} s")

    eng_single: list[tuple[float, float]] = []
    for seq, p_ref, d_ref in zip(seqs, ref_probs, ref_diffs):
        st, resp = http_post(base + "/rerank", {"inputs": [seq]})
        if st != 200 or not resp.get("ok"):
            print("FAIL: /rerank failed:", st, resp)
            return 1
        p_eng = float(resp["scores"][0])
        d_eng = float(resp["logit_diffs"][0])
        eng_single.append((p_eng, d_eng))
        print(f"{len(seq):>6} {resp.get('npu_ms', 0):>3.0f} {p_eng:>10.6f} {p_ref:>10.6f} "
              f"{d_eng:>10.4f} {d_ref:>10.4f} {abs(d_eng - d_ref):>9.4f}")

    abs_diffs = [abs(e[1] - r) for e, r in zip(eng_single, ref_diffs)]
    max_abs_diff = max(abs_diffs)
    corr = correlation([e[1] for e in eng_single], ref_diffs)
    eng_order = sorted(range(len(seqs)), key=lambda i: -eng_single[i][1])
    ref_order = sorted(range(len(seqs)), key=lambda i: -ref_diffs[i])
    print(f"max |diff_engine - diff_ref| = {max_abs_diff:.4f}, corr = {corr:.6f}")
    print(f"score order: engine={eng_order} ref={ref_order} match={eng_order == ref_order}")

    print("\n--- batch request (all pairs in one POST /rerank) ---")
    st, resp = http_post(base + "/rerank", {"inputs": seqs})
    if st != 200 or not resp.get("ok"):
        print("FAIL: batch /rerank failed:", st, resp)
        return 1
    batch_eps = 0.0
    for i in range(len(seqs)):
        batch_eps = max(
            batch_eps,
            abs(float(resp["scores"][i]) - eng_single[i][0]),
            abs(float(resp["logit_diffs"][i]) - eng_single[i][1]),
        )
    print(f"batch count={resp['count']} max_eps(batch vs single)={batch_eps:.3g} "
          f"total_ms={resp['total_ms']:.1f} npu_ms={resp['npu_ms']:.1f} "
          f"host_ms={resp['host_ms']:.1f}")

    print("\n--- ranking: relevant vs irrelevant (engine vs reference) ---")
    q = "What is the capital of China?"
    candidates = [
        ("Beijing", "The capital of China is Beijing."),
        ("Gravity", "Gravity is a force that attracts two bodies towards each other."),
        ("Paris", "Paris is the capital and largest city of France."),
        ("NPU", "Батчевый int8 GEMM на AIE2: тайл 64x64x32, двойная буферизация."),
        ("Long", ("The quick brown fox jumps over the lazy dog. " * 80) +
         "The capital of China is Beijing."),
    ]
    cand_seqs = [ref.tokenize_pair(q, d) for _, d in candidates]
    print("candidate token lengths:", [len(s) for s in cand_seqs])
    st, resp = http_post(base + "/rerank", {"inputs": cand_seqs})
    if st != 200 or not resp.get("ok"):
        print("FAIL: candidate /rerank failed:", st, resp)
        return 1
    ref_p, ref_d = ref.score_pairs(q, [d for _, d in candidates])
    eng_d = [float(v) for v in resp["logit_diffs"]]
    eng_p = [float(v) for v in resp["scores"]]
    for (name, _), ep, ed, rp, rd in zip(candidates, eng_p, eng_d, ref_p, ref_d):
        print(f"{name:<8} engine(P={ep:.6f}, diff={ed:8.3f})  ref(P={rp:.6f}, diff={rd:8.3f})")
    eng_rank = sorted(range(len(candidates)), key=lambda i: -eng_d[i])
    ref_rank = sorted(range(len(candidates)), key=lambda i: -ref_d[i])
    print(f"rank engine={eng_rank} ref={ref_rank} top1_agree={eng_rank[0] == ref_rank[0]}")
    # sanity: relevant doc must beat unrelated docs in the engine score
    relevant_ok = eng_d[0] > eng_d[1] and eng_d[0] > eng_d[2] and eng_d[0] > eng_d[3]

    print("\n--- error handling ---")
    bad_cases = [
        ("empty inputs", {"inputs": []}),
        ("empty sequence", {"inputs": [[]]}),
        ("too long", {"inputs": [[1] * 513]}),
        ("bad token id", {"inputs": [[999999]]}),
        ("negative token id", {"inputs": [[-1]]}),
        ("non-int token", {"inputs": [[1.5]]}),
    ]
    errors_ok = True
    for name, payload in bad_cases:
        st, resp = http_post(base + "/rerank", payload)
        ok = st == 400 and not resp.get("ok")
        errors_ok = errors_ok and ok
        print(f"{name:<18} status={st} ok={ok} error={resp.get('error', '')[:60]}")

    print("\n--- timing (median / p90 over "
          f"{opts.iters} runs) ---")
    single_tokens = len(seqs[0])
    single_samples = []
    for _ in range(opts.iters):
        t0 = time.perf_counter()
        st, resp = http_post(base + "/rerank", {"inputs": [seqs[0]]})
        wall = (time.perf_counter() - t0) * 1000.0
        assert st == 200 and resp.get("ok")
        single_samples.append((wall, float(resp["total_ms"]), float(resp["npu_ms"]),
                               float(resp["host_ms"])))
    batch_tokens = sum(len(s) for s in seqs)
    batch_samples = []
    for _ in range(opts.iters):
        t0 = time.perf_counter()
        st, resp = http_post(base + "/rerank", {"inputs": seqs})
        wall = (time.perf_counter() - t0) * 1000.0
        assert st == 200 and resp.get("ok")
        batch_samples.append((wall, float(resp["total_ms"]), float(resp["npu_ms"]),
                              float(resp["host_ms"])))

    def med(samples, idx):
        return statistics.median(s[idx] for s in samples)

    def p90(samples, idx):
        return pct([s[idx] for s in samples], 0.9)

    print(f"single token_len={single_tokens} (M variant {64 if single_tokens <= 64 else 256 if single_tokens <= 256 else 512}):")
    print(f"  client_ms median={med(single_samples, 0):.1f} p90={p90(single_samples, 0):.1f}")
    print(f"  total_ms  median={med(single_samples, 1):.1f} p90={p90(single_samples, 1):.1f}")
    print(f"  npu_ms    median={med(single_samples, 2):.1f} p90={p90(single_samples, 2):.1f}")
    print(f"  host_ms   median={med(single_samples, 3):.1f} p90={p90(single_samples, 3):.1f}")
    print(f"batch count={len(seqs)} total_tokens={batch_tokens}:")
    print(f"  client_ms median={med(batch_samples, 0):.1f} p90={p90(batch_samples, 0):.1f}")
    print(f"  total_ms  median={med(batch_samples, 1):.1f} p90={p90(batch_samples, 1):.1f}")
    print(f"  npu_ms    median={med(batch_samples, 2):.1f} p90={p90(batch_samples, 2):.1f}")
    print(f"  host_ms   median={med(batch_samples, 3):.1f} p90={p90(batch_samples, 3):.1f}")

    ok = (
        max_abs_diff <= opts.max_logit_diff
        and corr >= opts.min_corr
        and eng_order == ref_order
        and batch_eps <= opts.min_batch_eps
        and eng_rank[0] == ref_rank[0]
        and relevant_ok
        and errors_ok
    )
    print(f"\nsummary: max_abs_logit_diff={max_abs_diff:.4f} (threshold {opts.max_logit_diff}), "
          f"corr={corr:.6f} (threshold {opts.min_corr}), order_match={eng_order == ref_order}, "
          f"batch_eps={batch_eps:.3g}, top1_agree={eng_rank[0] == ref_rank[0]}, "
          f"relevant_beats_unrelated={relevant_ok}, errors_ok={errors_ok}")
    print("PASS" if ok else "FAIL")
    ref.close()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
