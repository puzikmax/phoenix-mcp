#!/usr/bin/env python3
"""Pure-numpy fp32 reference for Qwen3-Reranker-0.6B (verification only).

Implements the official Transformers usage from the model card: encoder-style
prompt prefix + "<Instruct>: ...\\n<Query>: ...\\n<Document>: ..." + assistant
suffix with an empty think block; the backbone is the Qwen3 decoder (shared with
engine qwen3.cpp), the scoring head is the tied lm_head evaluated at the "yes"
(id 9693) and "no" (id 2152) rows of embed_tokens at the last position.

Score = sigmoid(yes_logit - no_logit) = P("yes") (monotone with the raw
logit_diff = yes_logit - no_logit returned by sentence-transformers).
Runs under fastflow Python (numpy + tokenizers); never imported by MCP.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen3_reference import Qwen3Reference, make_tokenizer  # noqa: E402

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
RERANKER_TRUE_TOKEN_ID = 9693  # "yes"
RERANKER_FALSE_TOKEN_ID = 2152  # "no"
RERANKER_MAX_LENGTH = 512


def build_pair_body(instruction: str, query: str, document: str) -> str:
    if instruction is None:
        instruction = RERANKER_DEFAULT_INSTRUCTION
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


class Qwen3RerankerReference:
    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.ref = Qwen3Reference(self.model_dir)
        self.hidden = self.ref.hidden
        self.max_length = RERANKER_MAX_LENGTH
        self.true_token_id = RERANKER_TRUE_TOKEN_ID
        self.false_token_id = RERANKER_FALSE_TOKEN_ID
        rows = self.ref.st.rows_f32(
            self.ref._pfx + "embed_tokens.weight",
            [self.true_token_id, self.false_token_id],
        )
        self.head_true = rows[0].astype(np.float32)
        self.head_false = rows[1].astype(np.float32)

        tok = make_tokenizer(self.model_dir)
        self._tok = tok
        self.prefix_ids = list(tok.encode(RERANKER_PREFIX).ids)
        self.suffix_ids = list(tok.encode(RERANKER_SUFFIX).ids)
        self.body_max_tokens = max(
            1, self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        )

    def close(self) -> None:
        self.ref.close()

    def tokenize_pair(self, query: str, document: str, instruction: str | None = None) -> list[int]:
        body = build_pair_body(
            RERANKER_DEFAULT_INSTRUCTION if instruction is None else instruction,
            query,
            document,
        )
        ids = list(self._tok.encode(body).ids)
        if len(ids) > self.body_max_tokens:
            ids = ids[: self.body_max_tokens]
        return self.prefix_ids + ids + self.suffix_ids

    def score_ids(self, seqs_ids: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        """Returns (P(yes), logit_diff) arrays for already-tokenized pairs."""
        hidden = self.ref.last_hidden_batch(seqs_ids)
        yes = (hidden.astype(np.float64) @ self.head_true.astype(np.float64)).astype(np.float32)
        no = (hidden.astype(np.float64) @ self.head_false.astype(np.float64)).astype(np.float32)
        diff = (yes - no).astype(np.float32)
        prob = (1.0 / (1.0 + np.exp(-diff.astype(np.float64)))).astype(np.float32)
        return prob, diff

    def score_pairs(self, query: str, documents: list[str], instruction: str | None = None):
        seqs = [self.tokenize_pair(query, d, instruction) for d in documents]
        prob, diff = self.score_ids(seqs)
        return [float(x) for x in prob], [float(x) for x in diff]


if __name__ == "__main__":
    model_dir = (
        Path(__file__).resolve().parents[2] / "models" / "Qwen3-Reranker-0.6B"
    )
    ref = Qwen3RerankerReference(model_dir)
    queries = ["What is the capital of China?", "Explain gravity"]
    docs = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other. "
        "It gives weight to physical objects and is responsible for the movement "
        "of planets around the sun.",
    ]
    print("prefix/suffix tokens:", len(ref.prefix_ids), len(ref.suffix_ids))
    for q, d in zip(queries, docs):
        p, diff = ref.score_pairs(q, [d])
        print(f"P(yes)={p[0]:.6f} logit_diff={diff[0]:.4f} tokens={len(ref.tokenize_pair(q, d))}")
    ref.close()
