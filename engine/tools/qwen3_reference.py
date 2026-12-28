#!/usr/bin/env python3
"""Pure-numpy fp32 reference for Qwen3-Embedding-0.6B (verification only).

Implements the Qwen3 decoder backbone as sentence-transformers runs it:
token embeddings, 28 layers of pre-RMSNorm causal GQA self-attention with
per-head Q/K RMSNorm and RoPE (theta=1e6), SwiGLU FFN, final RMSNorm,
last-token pooling, L2 normalization. Used to validate the NPU engine
(engine/ -> npu-encoder.exe) - never imported by the MCP server.

Runs under the fastflow Python (numpy; tokenizers for encode()).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

QWEN3_QUERY_TASK = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
QWEN3_QUERY_PREFIX = f"Instruct: {QWEN3_QUERY_TASK}\nQuery:"
QWEN3_DOC_PREFIX = ""
QWEN3_EOS_ID = 151643


# --- RMSNorm / SiLU (fp32) -------------------------------------------------

def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    var = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    return (x * inv * w).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    pos = x >= 0
    # Stable branch avoids exp overflow warnings for large negative inputs.
    out = np.empty_like(x, dtype=np.float32)
    out[pos] = x[pos] / (np.float32(1.0) + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = x[~pos] * ex / (np.float32(1.0) + ex)
    return out


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    nrm = np.sqrt(np.sum(x64 * x64, axis=-1, keepdims=True))
    return (x64 / np.maximum(nrm, 1e-12)).astype(np.float32)


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = math.sqrt(float(a @ a)) * math.sqrt(float(b @ b))
    return float(a @ b) / denom if denom > 0 else 0.0


# --- safetensors (F32 / BF16) ----------------------------------------------

def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


class SafeTensors:
    """Minimal read-only .safetensors reader for F32/BF16 tensors."""

    def __init__(self, path: str | Path):
        self._path = Path(path)
        self._f = open(self._path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        hdr = json.loads(self._f.read(n).decode("utf-8"))
        hdr.pop("__metadata__", None)
        self._base = 8 + n
        self._meta = hdr

    def close(self) -> None:
        self._f.close()

    def _shape(self, name: str) -> list[int]:
        return [int(d) for d in self._meta[name]["shape"]]

    def get_f32(self, name: str) -> np.ndarray:
        t = self._meta[name]
        dtype = t["dtype"]
        begin, end = t["data_offsets"]
        self._f.seek(self._base + begin)
        buf = self._f.read(end - begin)
        shape = self._shape(name)
        if dtype == "F32":
            return np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        if dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            return _bf16_to_f32(u16)
        raise ValueError(f"{name}: unsupported dtype {dtype}")

    def rows_f32(self, name: str, ids: list[int] | np.ndarray) -> np.ndarray:
        """Read only the selected rows of a 2-D F32/BF16 tensor."""
        t = self._meta[name]
        dtype = t["dtype"]
        shape = self._shape(name)
        if len(shape) != 2:
            raise ValueError(f"{name}: expected 2-D tensor")
        cols = shape[1]
        esize = 4 if dtype == "F32" else 2 if dtype == "BF16" else 0
        if esize == 0:
            raise ValueError(f"{name}: unsupported dtype {dtype}")
        begin = t["data_offsets"][0]
        ids_arr = np.asarray(ids, dtype=np.int64)
        out = np.empty((len(ids_arr), cols), dtype=np.float32)
        # Read contiguous runs when ids line up; otherwise row by row.
        for i, row in enumerate(ids_arr):
            self._f.seek(self._base + begin + int(row) * cols * esize)
            buf = self._f.read(cols * esize)
            if dtype == "F32":
                out[i] = np.frombuffer(buf, dtype="<f4")
            else:
                out[i] = _bf16_to_f32(np.frombuffer(buf, dtype="<u2"))
        return out


class Qwen3Reference:
    """fp32 Qwen3-Embedding-0.6B forward in numpy (layer-by-layer weights)."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != "qwen3":
            raise ValueError(f"unexpected model_type: {cfg.get('model_type')}")
        self.hidden = int(cfg["hidden_size"])
        self.ffn = int(cfg["intermediate_size"])
        self.layers_n = int(cfg["num_hidden_layers"])
        self.heads = int(cfg["num_attention_heads"])
        self.kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg.get("rope_theta", 1000000.0))
        self.vocab = int(cfg["vocab_size"])
        if self.heads % self.kv_heads != 0:
            raise ValueError("num_attention_heads not divisible by num_key_value_heads")
        self.group = self.heads // self.kv_heads
        self.q_dim = self.heads * self.head_dim
        self.kv_dim = self.kv_heads * self.head_dim

        self.st = SafeTensors(model_dir / "model.safetensors")
        # Embedding checkpoints use bare names ("layers.0..."); reranker
        # checkpoints wrap the decoder under "model." ("model.layers.0...").
        self._pfx = "model." if "model.embed_tokens.weight" in self.st._meta else ""
        # Small tensors (norms) are cached; big linear weights are read per
        # layer per call to keep peak memory low.
        self.final_norm = self.st.get_f32(self._pfx + "norm.weight")
        self.norms = []
        for l in range(self.layers_n):
            p = self._pfx + f"layers.{l}."
            self.norms.append({
                "in": self.st.get_f32(p + "input_layernorm.weight"),
                "post": self.st.get_f32(p + "post_attention_layernorm.weight"),
                "q": self.st.get_f32(p + "self_attn.q_norm.weight"),
                "k": self.st.get_f32(p + "self_attn.k_norm.weight"),
            })

        inv_freq = np.float32(1.0) / (
            np.float32(self.rope_theta)
            ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / np.float32(self.head_dim))
        )
        self.inv_freq = inv_freq.astype(np.float32)

    def close(self) -> None:
        self.st.close()

    def _rope_tables(self, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
        pos = np.arange(seq_len, dtype=np.float32)
        freqs = pos[:, None] * self.inv_freq[None, :]  # [S, hd/2]
        return np.cos(freqs).astype(np.float32), np.sin(freqs).astype(np.float32)

    def _apply_rope(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> None:
        """In-place RoPE on x[seq, heads, head_dim] (rotate-half convention)."""
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        c = cos[:, None, :]
        s = sin[:, None, :]
        # HF: x*cos + cat(-x2, x1)*sin
        r1 = x1 * c - x2 * s
        r2 = x2 * c + x1 * s
        x[..., :half] = r1
        x[..., half:] = r2

    def _attention_one(self, q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Causal GQA for one sequence: q[L, nh, hd], k/v[L, nkv, hd]."""
        L = q.shape[0]
        hd = self.head_dim
        scale = np.float32(1.0 / math.sqrt(hd))
        qh = q.transpose(1, 0, 2)  # [nh, L, hd]
        kh = k.transpose(1, 0, 2)  # [nkv, L, hd]
        vh = v.transpose(1, 0, 2)
        # Repeat KV heads for GQA: [nh, L, hd]
        kh = np.repeat(kh, self.group, axis=0)
        vh = np.repeat(vh, self.group, axis=0)
        scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale  # [nh, L, L]
        mask = np.triu(np.ones((L, L), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], np.float32(-1e30), scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores, dtype=np.float32)
        probs = probs / probs.sum(axis=-1, keepdims=True)
        out = np.matmul(probs, vh)  # [nh, L, hd]
        return out.transpose(1, 0, 2).reshape(L, self.heads * hd)

    def _forward_batch(self, seqs_ids: list[list[int]]) -> tuple[np.ndarray, list[int]]:
        """Runs the decoder and returns (final-RMSNorm hidden [total, hidden], last_idx)."""
        if not seqs_ids:
            raise ValueError("empty batch")
        lengths = [len(s) for s in seqs_ids]
        if any(L == 0 for L in lengths):
            raise ValueError("empty sequence")
        offsets = np.cumsum([0] + lengths[:-1]).tolist()
        total = int(sum(lengths))
        all_ids: list[int] = []
        for s in seqs_ids:
            for tok in s:
                if tok < 0 or tok >= self.vocab:
                    raise ValueError(f"token id out of range: {tok}")
                all_ids.append(int(tok))

        # Token embedding lookup (no embedding norm in Qwen3).
        x = self.st.rows_f32(self._pfx + "embed_tokens.weight", all_ids).astype(np.float32)

        max_len = max(lengths)
        cos_tab, sin_tab = self._rope_tables(max_len)

        for l in range(self.layers_n):
            p = self._pfx + f"layers.{l}."
            nw = self.norms[l]
            # 1) pre-attention RMSNorm + fused QKV projection.
            h = rms_norm(x, nw["in"], self.eps)
            qw = self.st.get_f32(p + "self_attn.q_proj.weight")
            kw = self.st.get_f32(p + "self_attn.k_proj.weight")
            vw = self.st.get_f32(p + "self_attn.v_proj.weight")
            qkv = qw @ h.T
            k = kw @ h.T
            v = vw @ h.T
            # GEMM output layout [out_features, tokens] -> [tokens, out_features].
            q = qkv.T.reshape(total, self.heads, self.head_dim)
            k = k.T.reshape(total, self.kv_heads, self.head_dim)
            v = v.T.reshape(total, self.kv_heads, self.head_dim)

            # 2) per-head Q/K RMSNorm.
            q = rms_norm(q.reshape(-1, self.head_dim), nw["q"], self.eps).reshape(
                total, self.heads, self.head_dim
            )
            k = rms_norm(k.reshape(-1, self.head_dim), nw["k"], self.eps).reshape(
                total, self.kv_heads, self.head_dim
            )

            # 3) RoPE + causal GQA attention per sequence.
            ctx = np.empty((total, self.q_dim), dtype=np.float32)
            for off, L in zip(offsets, lengths):
                qs = q[off:off + L]
                ks = k[off:off + L]
                vs = v[off:off + L]
                self._apply_rope(qs, cos_tab[:L], sin_tab[:L])
                self._apply_rope(ks, cos_tab[:L], sin_tab[:L])
                ctx[off:off + L] = self._attention_one(qs, ks, vs)

            # 4) output projection + residual.
            ow = self.st.get_f32(p + "self_attn.o_proj.weight")  # [H, q_dim]
            o = ctx @ ow.T
            x = (x + o).astype(np.float32)

            # 5) post-attention RMSNorm + SwiGLU FFN + residual.
            h2 = rms_norm(x, nw["post"], self.eps)
            gw = self.st.get_f32(p + "mlp.gate_proj.weight")  # [F, H]
            uw = self.st.get_f32(p + "mlp.up_proj.weight")    # [F, H]
            gate = h2 @ gw.T
            up = h2 @ uw.T
            act = (silu(gate) * up).astype(np.float32)
            dw = self.st.get_f32(p + "mlp.down_proj.weight")  # [H, F]
            down = act @ dw.T
            x = (x + down).astype(np.float32)

        x = rms_norm(x, self.final_norm, self.eps)
        last_idx = [off + L - 1 for off, L in zip(offsets, lengths)]
        return x, last_idx

    def last_hidden_batch(self, seqs_ids: list[list[int]]) -> np.ndarray:
        """Returns final-RMSNorm hidden state at the last token [B, hidden]."""
        x, last_idx = self._forward_batch(seqs_ids)
        return x[last_idx]

    def embed_batch(self, seqs_ids: list[list[int]]) -> np.ndarray:
        """Returns L2-normalized fp32 embeddings [B, hidden]."""
        return l2_normalize(self.last_hidden_batch(seqs_ids))

    def embed_ids(self, ids: list[int]) -> np.ndarray:
        return self.embed_batch([ids])[0]


# --- tokenizer (fastflow `tokenizers`, only for tests/tools) -----------------

def make_tokenizer(model_dir: str | Path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    return tok.compile()


def encode(compiled_tok, text: str, max_length: int | None = None) -> list[int]:
    ids = list(compiled_tok.encode(text).ids)
    if max_length is not None:
        ids = ids[:max_length]
    return ids


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(Path(__file__).resolve().parents[2] / "models" / "Qwen3-Embedding-0.6B"))
    opts = ap.parse_args()
    ref = Qwen3Reference(opts.model_dir)
    tok = make_tokenizer(opts.model_dir)
    queries = ["What is the capital of China?", "Explain gravity"]
    docs = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. "
        "It gives weight to physical objects and is responsible for the movement "
        "of planets around the sun.",
    ]
    q_ids = [encode(tok, QWEN3_QUERY_PREFIX + q) for q in queries]
    d_ids = [encode(tok, QWEN3_DOC_PREFIX + d) for d in docs]
    embs = ref.embed_batch(q_ids + d_ids)
    scores = embs[:2] @ embs[2:].T
    print("query token lengths:", [len(x) for x in q_ids])
    print("doc token lengths:", [len(x) for x in d_ids])
    print("scores:\n", scores)
    ref.close()
