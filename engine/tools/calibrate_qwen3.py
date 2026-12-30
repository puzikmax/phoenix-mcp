#!/usr/bin/env python3
"""Offline SmoothQuant calibration for Qwen3-0.6B (embedding or reranker).

Computes per-layer per-input-channel smoothing scales

    s_j = max(|X_j|)^0.5 / max(|W_j|)^0.5

from fp32 activations collected over a deterministic sample of repository
code/docs and the corresponding weight columns. The scales are written as a
compact BF16 binary (`smoothquant.bin`) into the model directory; the C++ engine
loads it optionally at model load time, folds s into the int8 projection
weights and 1/s into the RMSNorm/SwiGLU/attention-output activations. Kernel
ABI, weight buffer sizes and NPU timing are unchanged.

Usage (fastflow Python, needs numpy + tokenizers):
  python engine/tools/calibrate_qwen3.py --model-dir models/Qwen3-Embedding-0.6B
  python engine/tools/calibrate_qwen3.py --model-dir models/Qwen3-Reranker-0.6B

Binary layout (little-endian):
  magic   8 bytes  "NPUSQ1\\0\\0"
  version u32      1
  layers  u32
  hidden  u32
  q_dim   u32      heads * head_dim
  ffn     u32
  resv    u32      0
  then for each layer BF16 scalars:
    qkv[hidden], o[q_dim], gateup[hidden], down[ffn]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_reference import (  # noqa: E402
    QWEN3_QUERY_PREFIX,
    Qwen3Reference,
    encode,
    make_tokenizer,
    rms_norm,
    silu,
)

REPO = Path(__file__).resolve().parents[2]
SMOOTHQUANT_MAGIC = b"NPUSQ1\x00\x00"

# Reranker prompt framing (must match qwen3_reranker_reference.py).
RERANKER_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
RERANKER_PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the '
    'Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
    "<|im_end|>\n<|im_start|>user\n"
)
RERANKER_SUFFIX = (
    "<|im_end|>\n<|im_start|>assistant\n thinking\n\n\n</think>\n\n"
)
RERANKER_MAX_LENGTH = 512


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even fp32 -> BF16 as uint16."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    # Add rounding bias including the lsb for ties-to-even.
    bias = np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return ((u + bias) >> np.uint32(16)).astype(np.uint16)


def bf16_bits_to_f32(u: np.ndarray) -> np.ndarray:
    return (u.astype(np.uint32) << np.uint32(16)).view(np.float32)


def collect_repo_texts(repo: Path, max_chars: int = 200000) -> list[tuple[str, str]]:
    """Return deterministic (relative_path, chunk_text) samples from repo files."""
    exts = {".py", ".cpp", ".h", ".c", ".md", ".txt", ".toml", ".json", ".ps1"}
    skip_dirs = {
        ".git", "models", "build", "third_party", "__pycache__", ".venv",
        "node_modules", ".opencode", "kernels",
    }
    files: list[Path] = []
    for p in repo.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        if any(part in skip_dirs for part in p.parts):
            continue
        try:
            if p.stat().st_size > 400_000:
                continue
        except OSError:
            continue
        files.append(p)
    files.sort(key=lambda p: p.relative_to(repo).as_posix().lower())

    # Mix source code and docs roughly evenly; include docs (Russian/English)
    # and code identifiers used by repository search.
    docs = [p for p in files if p.suffix.lower() in {".md", ".txt"}]
    code = [p for p in files if p not in docs]
    ordered: list[Path] = []
    di = ci = 0
    while di < len(docs) or ci < len(code):
        if ci < len(code):
            ordered.append(code[ci])
            ci += 1
        if di < len(docs):
            ordered.append(docs[di])
            di += 1

    chunks: list[tuple[str, str]] = []
    total = 0
    lines_per_chunk = 60
    for p in ordered:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        rel = p.relative_to(repo).as_posix()
        for start in range(0, len(lines), lines_per_chunk):
            chunk = "\n".join(lines[start:start + lines_per_chunk])
            if len(chunk.strip()) < 80:
                continue
            chunks.append((f"{rel}:{start + 1}", chunk))
            total += len(chunk)
            if total >= max_chars:
                return chunks
    return chunks


def build_embedding_sequences(ref: Qwen3Reference, tok, opts, chunks) -> list[list[int]]:
    seqs: list[list[int]] = []
    # 1) a few query-style prompts (instruction prefix) built from file names
    # and short documentation lines, so the query prompt distribution is
    # represented in activation calibration too. They go first so the token
    # budget cannot drop them before the larger document chunks.
    queries = []
    for path, chunk in chunks[:8]:
        first = next((ln.strip() for ln in chunk.splitlines() if ln.strip()), "")
        queries.append(f"find code related to {path.split(':')[0]}")
        if 20 <= len(first) <= 120:
            queries.append(first)
    for q in queries[: max(1, opts.queries)]:
        ids = encode(tok, QWEN3_QUERY_PREFIX + q, opts.max_len)
        if ids:
            seqs.append(ids)
    # 2) repository code/doc chunks as documents (no prefix).
    for _, chunk in chunks:
        ids = encode(tok, chunk, opts.max_len)
        if ids:
            seqs.append(ids)
    return seqs


def build_reranker_sequences(ref: Qwen3Reference, tok, opts, chunks) -> list[list[int]]:
    prefix_ids = list(tok.encode(RERANKER_PREFIX).ids)
    suffix_ids = list(tok.encode(RERANKER_SUFFIX).ids)
    body_max = max(1, RERANKER_MAX_LENGTH - len(prefix_ids) - len(suffix_ids))
    queries = [
        "What is the capital of China?",
        "Explain gravity",
        "python function to read a binary file",
        "how does hybrid search and RRF fusion work?",
        "как ускорить матричное умножение на NPU?",
        "npu-encoder HTTP daemon reranker",
        "cross-workspace search extra_workspaces",
        "smoothquant int8 activation calibration",
    ]
    seqs: list[list[int]] = []
    for i, (_, chunk) in enumerate(chunks):
        q = queries[i % len(queries)]
        body = f"<Instruct>: {RERANKER_DEFAULT_INSTRUCTION}\n<Query>: {q}\n<Document>: {chunk}"
        ids = list(tok.encode(body).ids)
        # Keep pairs shorter than the 512-token cap so calibration covers more
        # distinct pairs within the token budget.
        cap = min(body_max, max(160, opts.max_len - len(prefix_ids) - len(suffix_ids)))
        if len(ids) > cap:
            ids = ids[:cap]
        if ids:
            seqs.append(prefix_ids + ids + suffix_ids)
    return seqs


def pack_batches(seqs: list[list[int]], token_budget: int) -> list[list[list[int]]]:
    batches: list[list[list[int]]] = []
    cur: list[list[int]] = []
    total = 0
    for s in seqs:
        if cur and total + len(s) > token_budget:
            batches.append(cur)
            cur, total = [], 0
        cur.append(s)
        total += len(s)
    if cur:
        batches.append(cur)
    return batches


def collect_activation_absmax(ref: Qwen3Reference, batches: list[list[list[int]]]):
    """Run fp32 forward and return per-layer input-channel absmax for all projections."""
    L = ref.layers_n
    H, F, QD = ref.hidden, ref.ffn, ref.q_dim
    act = {
        "qkv": np.zeros((L, H), dtype=np.float32),
        "o": np.zeros((L, QD), dtype=np.float32),
        "gateup": np.zeros((L, H), dtype=np.float32),
        "down": np.zeros((L, F), dtype=np.float32),
    }
    update = lambda dst, rows: np.maximum(dst, np.max(np.abs(rows), axis=0), out=dst)

    for seqs_ids in batches:
        lengths = [len(s) for s in seqs_ids]
        offsets = np.cumsum([0] + lengths[:-1]).tolist()
        total = int(sum(lengths))
        all_ids = [int(tok) for s in seqs_ids for tok in s]
        x = ref.st.rows_f32(ref._pfx + "embed_tokens.weight", all_ids).astype(np.float32)
        max_len = max(lengths)
        cos_tab, sin_tab = ref._rope_tables(max_len)

        for l in range(L):
            p = ref._pfx + f"layers.{l}."
            nw = ref.norms[l]
            # 1) pre-attention RMSNorm + fused QKV.
            h = rms_norm(x, nw["in"], ref.eps)
            update(act["qkv"][l], h)
            qw = ref.st.get_f32(p + "self_attn.q_proj.weight")
            kw = ref.st.get_f32(p + "self_attn.k_proj.weight")
            vw = ref.st.get_f32(p + "self_attn.v_proj.weight")
            q = (qw @ h.T).T.reshape(total, ref.heads, ref.head_dim)
            k = (kw @ h.T).T.reshape(total, ref.kv_heads, ref.head_dim)
            v = (vw @ h.T).T.reshape(total, ref.kv_heads, ref.head_dim)
            # 2) per-head Q/K RMSNorm.
            q = rms_norm(q.reshape(-1, ref.head_dim), nw["q"], ref.eps).reshape(
                total, ref.heads, ref.head_dim
            )
            k = rms_norm(k.reshape(-1, ref.head_dim), nw["k"], ref.eps).reshape(
                total, ref.kv_heads, ref.head_dim
            )
            # 3) RoPE + causal GQA attention.
            ctx = np.empty((total, QD), dtype=np.float32)
            for off, slen in zip(offsets, lengths):
                qs, ks, vs = q[off:off + slen], k[off:off + slen], v[off:off + slen]
                ref._apply_rope(qs, cos_tab[:slen], sin_tab[:slen])
                ref._apply_rope(ks, cos_tab[:slen], sin_tab[:slen])
                ctx[off:off + slen] = ref._attention_one(qs, ks, vs)
            update(act["o"][l], ctx)
            # 4) output projection + residual.
            ow = ref.st.get_f32(p + "self_attn.o_proj.weight")
            x = (x + ctx @ ow.T).astype(np.float32)
            # 5) post-attention RMSNorm + SwiGLU.
            h2 = rms_norm(x, nw["post"], ref.eps)
            update(act["gateup"][l], h2)
            gw = ref.st.get_f32(p + "mlp.gate_proj.weight")
            uw = ref.st.get_f32(p + "mlp.up_proj.weight")
            gate = h2 @ gw.T
            up = h2 @ uw.T
            a = (silu(gate) * up).astype(np.float32)
            update(act["down"][l], a)
            dw = ref.st.get_f32(p + "mlp.down_proj.weight")
            x = (x + a @ dw.T).astype(np.float32)
    return act


def compute_scales(ref: Qwen3Reference, act: dict, alpha: float, clamp_ratio: float):
    """Combine activation absmax with weight column absmax into scales per layer."""
    L = ref.layers_n
    H, F, QD = ref.hidden, ref.ffn, ref.q_dim
    scales = {
        "qkv": np.empty((L, H), dtype=np.float32),
        "o": np.empty((L, QD), dtype=np.float32),
        "gateup": np.empty((L, H), dtype=np.float32),
        "down": np.empty((L, F), dtype=np.float32),
    }
    floor = 1e-8
    for l in range(L):
        p = ref._pfx + f"layers.{l}."
        qw = np.abs(ref.st.get_f32(p + "self_attn.q_proj.weight")).max(axis=0)
        kw = np.abs(ref.st.get_f32(p + "self_attn.k_proj.weight")).max(axis=0)
        vw = np.abs(ref.st.get_f32(p + "self_attn.v_proj.weight")).max(axis=0)
        w_qkv = np.maximum.reduce([qw, kw, vw])
        w_o = np.abs(ref.st.get_f32(p + "self_attn.o_proj.weight")).max(axis=0)
        gw = np.abs(ref.st.get_f32(p + "mlp.gate_proj.weight")).max(axis=0)
        uw = np.abs(ref.st.get_f32(p + "mlp.up_proj.weight")).max(axis=0)
        w_gateup = np.maximum(gw, uw)
        w_down = np.abs(ref.st.get_f32(p + "mlp.down_proj.weight")).max(axis=0)

        for key, wmax in (
            ("qkv", w_qkv),
            ("o", w_o),
            ("gateup", w_gateup),
            ("down", w_down),
        ):
            amax = np.maximum(act[key][l].astype(np.float64), floor)
            wamax = np.maximum(wmax.astype(np.float64), floor)
            s = (amax ** alpha) / (wamax ** (1.0 - alpha))
            # Keep dynamic-range transfer bounded, then normalize geometric mean
            # to 1 (the smoothing transform is invariant to a global constant).
            s = np.clip(s, 1.0 / clamp_ratio, clamp_ratio)
            s /= math.exp(float(np.mean(np.log(s))))
            scales[key][l] = s.astype(np.float32)
    return scales


def write_smoothquant(path: Path, ref: Qwen3Reference, scales: dict) -> None:
    header = bytearray(SMOOTHQUANT_MAGIC)
    header += struct.pack(
        "<IIIIII",
        1,
        ref.layers_n,
        ref.hidden,
        ref.q_dim,
        ref.ffn,
        0,
    )
    assert len(header) == 32
    parts = [bytes(header)]
    for l in range(ref.layers_n):
        for key in ("qkv", "o", "gateup", "down"):
            parts.append(f32_to_bf16_bits(scales[key][l]).astype("<u2").tobytes())
    data = b"".join(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--output", default=None,
                    help="output path (default: <model-dir>/smoothquant.bin)")
    ap.add_argument("--kind", choices=["auto", "embed", "rerank"], default="auto")
    ap.add_argument("--repo", default=str(REPO))
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="total calibration tokens (across samples)")
    ap.add_argument("--max-len", type=int, default=256,
                    help="max tokens per embedding sample")
    ap.add_argument("--batch-tokens", type=int, default=512)
    ap.add_argument("--queries", type=int, default=8,
                    help="number of query-style samples added for embeddings")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--clamp-ratio", type=float, default=100.0)
    opts = ap.parse_args()

    model_dir = Path(opts.model_dir)
    ref = Qwen3Reference(model_dir)
    try:
        kind = opts.kind
        if kind == "auto":
            kind = "rerank" if ref._pfx == "model." else "embed"
        tok = make_tokenizer(model_dir)
        chunks = collect_repo_texts(Path(opts.repo))
        if kind == "rerank":
            seqs = build_reranker_sequences(ref, tok, opts, chunks)
        else:
            seqs = build_embedding_sequences(ref, tok, opts, chunks)

        # Trim to token budget deterministically.
        kept: list[list[int]] = []
        total = 0
        for s in seqs:
            if kept and total + len(s) > opts.max_tokens:
                break
            kept.append(s)
            total += len(s)
        if not kept:
            print("no calibration sequences")
            return 1
        batches = pack_batches(kept, max(1, opts.batch_tokens))
        print(f"model={model_dir} kind={kind} layers={ref.layers_n} "
              f"sequences={len(kept)} tokens={total} batches={len(batches)}")
        print(f"calibrating activations (alpha={opts.alpha}) ...")
        act = collect_activation_absmax(ref, batches)
        print("computing scales from activation/weight column absmax ...")
        scales = compute_scales(ref, act, opts.alpha, opts.clamp_ratio)
        out = Path(opts.output) if opts.output else model_dir / "smoothquant.bin"
        write_smoothquant(out, ref, scales)
        for key in ("qkv", "o", "gateup", "down"):
            v = scales[key]
            print(f"  {key:<6} shape={v.shape} min={v.min():.4f} "
                  f"max={v.max():.4f} mean={v.mean():.4f}")
        print(f"wrote {out} ({out.stat().st_size} bytes)")
        return 0
    finally:
        ref.close()


if __name__ == "__main__":
    raise SystemExit(main())
