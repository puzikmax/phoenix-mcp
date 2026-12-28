#!/usr/bin/env python3
"""Pure-numpy fp32 reference for multilingual-e5-small (verification only).

Implements the BERT post-LN encoder exactly as sentence-transformers runs it
(embeddings + LN, 12 layers of self-attention + FFN with erf-GELU, mean pooling
over real tokens, L2 normalization). Used to validate the NPU engine
(engine/ -> npu-encoder.exe) — never imported by the MCP server.

Runs under the fastflow Python (numpy; tokenizers for encode()).
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np

E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
PAD_ID = 1


# --- erf-GELU (Abramowitz & Stegun 7.1.26, |err| < 1.5e-7 ~ fp32) -----------

def _erf(z: np.ndarray) -> np.ndarray:
    sign = np.sign(z)
    x = np.abs(z)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592) * t
    return sign * (1.0 - poly * np.exp(-x * x))


def gelu(x: np.ndarray) -> np.ndarray:
    return (0.5 * x * (1.0 + _erf(x * np.float32(0.7071067811865476)))).astype(np.float32)


def layer_norm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps) * w + b).astype(np.float32)


class SafeTensors:
    """Minimal read-only .safetensors reader (F32 tensors only)."""

    def __init__(self, path: str | Path):
        self._f = open(path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        hdr = json.loads(self._f.read(n).decode("utf-8"))
        hdr.pop("__metadata__", None)
        self._base = 8 + n
        self._meta = hdr

    def get(self, name: str) -> np.ndarray:
        t = self._meta[name]
        if t["dtype"] != "F32":
            raise ValueError(f"{name}: dtype {t['dtype']} != F32")
        begin, end = t["data_offsets"]
        self._f.seek(self._base + begin)
        buf = self._f.read(end - begin)
        return np.frombuffer(buf, dtype="<f4").reshape(t["shape"]).copy()


class E5Reference:
    """fp32 multilingual-e5-small forward in numpy."""

    def __init__(self, model_dir: str | Path):
        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.hidden = int(cfg["hidden_size"])
        self.ffn = int(cfg["intermediate_size"])
        self.layers_n = int(cfg["num_hidden_layers"])
        self.heads = int(cfg["num_attention_heads"])
        self.head_dim = self.hidden // self.heads
        self.eps = float(cfg["layer_norm_eps"])
        self.max_pos = int(cfg["max_position_embeddings"])
        self.vocab = int(cfg["vocab_size"])

        st = SafeTensors(model_dir / "model.safetensors")
        self.word = st.get("embeddings.word_embeddings.weight")
        self.pos = st.get("embeddings.position_embeddings.weight")
        self.type0 = st.get("embeddings.token_type_embeddings.weight")[0]
        self.emb_ln_w = st.get("embeddings.LayerNorm.weight")
        self.emb_ln_b = st.get("embeddings.LayerNorm.bias")
        self.layers = []
        for i in range(self.layers_n):
            p = f"encoder.layer.{i}."
            self.layers.append({
                "qw": st.get(p + "attention.self.query.weight"),
                "qb": st.get(p + "attention.self.query.bias"),
                "kw": st.get(p + "attention.self.key.weight"),
                "kb": st.get(p + "attention.self.key.bias"),
                "vw": st.get(p + "attention.self.value.weight"),
                "vb": st.get(p + "attention.self.value.bias"),
                "ow": st.get(p + "attention.output.dense.weight"),
                "ob": st.get(p + "attention.output.dense.bias"),
                "lna_w": st.get(p + "attention.output.LayerNorm.weight"),
                "lna_b": st.get(p + "attention.output.LayerNorm.bias"),
                "uw": st.get(p + "intermediate.dense.weight"),
                "ub": st.get(p + "intermediate.dense.bias"),
                "dw": st.get(p + "output.dense.weight"),
                "db": st.get(p + "output.dense.bias"),
                "lnf_w": st.get(p + "output.LayerNorm.weight"),
                "lnf_b": st.get(p + "output.LayerNorm.bias"),
            })

    def embed_ids(self, ids: list[int]) -> np.ndarray:
        ids_arr = np.asarray(ids, dtype=np.int64)
        seq = len(ids_arr)
        if seq == 0 or seq > self.max_pos:
            raise ValueError(f"sequence length {seq} out of range 1..{self.max_pos}")
        x = (self.word[ids_arr] + self.pos[:seq] + self.type0).astype(np.float32)
        x = layer_norm(x, self.emb_ln_w, self.emb_ln_b, self.eps)
        nh, hd = self.heads, self.head_dim
        scale = np.float32(1.0 / math.sqrt(hd))
        for lw in self.layers:
            q = (x @ lw["qw"].T + lw["qb"]).astype(np.float32)
            k = (x @ lw["kw"].T + lw["kb"]).astype(np.float32)
            v = (x @ lw["vw"].T + lw["vb"]).astype(np.float32)
            q = q.reshape(seq, nh, hd).transpose(1, 0, 2)
            k = k.reshape(seq, nh, hd).transpose(1, 0, 2)
            v = v.reshape(seq, nh, hd).transpose(1, 0, 2)
            scores = (q @ k.transpose(0, 2, 1)) * scale
            scores = scores - scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / probs.sum(axis=-1, keepdims=True)
            ctx = (probs @ v).transpose(1, 0, 2).reshape(seq, self.hidden)
            o = (ctx @ lw["ow"].T + lw["ob"]).astype(np.float32)
            x = layer_norm(x + o, lw["lna_w"], lw["lna_b"], self.eps)
            up = gelu((x @ lw["uw"].T + lw["ub"]).astype(np.float32))
            down = (up @ lw["dw"].T + lw["db"]).astype(np.float32)
            x = layer_norm(x + down, lw["lnf_w"], lw["lnf_b"], self.eps)
        emb = x.mean(axis=0).astype(np.float32)
        nrm = float(np.sqrt(np.sum(emb.astype(np.float64) ** 2)))
        return (emb / np.float32(max(nrm, 1e-12))).astype(np.float32)


# --- tokenizer (fastflow `tokenizers`, only for tests/tools) -----------------

def make_tokenizer(model_dir: str | Path):
    from tokenizers import Padding, Tokenizer, Truncation

    tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    tok.padding = Padding(pad_id=PAD_ID, pad_token="<pad>")
    tok.truncation = Truncation(max_length=512)
    return tok.compile()


def encode(compiled_tok, text: str) -> list[int]:
    return list(compiled_tok.encode(text).ids)


def cosine(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = math.sqrt(float(a @ a)) * math.sqrt(float(b @ b))
    return float(a @ b) / denom if denom > 0 else 0.0
