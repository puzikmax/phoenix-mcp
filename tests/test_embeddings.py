from __future__ import annotations

import hashlib
import math
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from _helpers import wait_idle, write

from npu_rag_mcp import config, vectors
from npu_rag_mcp.embeddings import EmbeddingService, _flush_due, _pack_rerank_inputs
from npu_rag_mcp.engine_client import EngineError
from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.search import _rerank_candidates, _rerank_pool_size, do_search, rrf_fuse
from npu_rag_mcp.store import Store

_WORD_RE = re.compile(r"[0-9A-Za-z_]+")


class FakeTokenizer:
    """Deterministic word-hash tokenizer for stdlib-only tests."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.rerank_calls: list[dict] = []
        self.closed = False

    def encode(self, texts, prefix, model_key, max_tokens):
        self.calls.append({"prefix": prefix, "model_key": model_key, "n": len(texts)})
        out: list[list[int]] = []
        for text in texts:
            words = _WORD_RE.findall((prefix + text).lower())
            ids = []
            for w in words:
                h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
                ids.append(1 + h % 50000)
            if not ids:
                ids = [1]
            out.append(ids[:max_tokens])
        return out

    def encode_rerank(
        self,
        query,
        documents,
        *,
        instruction,
        model_dir,
        max_tokens,
        bucket_tokens=0,
        bucket_slack=0,
    ):
        self.rerank_calls.append(
            {
                "query": query,
                "n": len(documents),
                "instruction": instruction,
                "model_dir": str(model_dir),
                "max_tokens": max_tokens,
                "bucket_tokens": bucket_tokens,
                "bucket_slack": bucket_slack,
            }
        )
        out: list[list[int]] = []
        for doc in documents:
            words = _WORD_RE.findall(f"{instruction} {query} {doc}".lower())
            ids = []
            for w in words:
                h = int(hashlib.blake2b(w.encode("utf-8"), digest_size=4).hexdigest(), 16)
                ids.append(1 + h % 50000)
            if not ids:
                ids = [1]
            body = ids[: max(1, max_tokens - 4)]
            out.append([11, 12] + body + [13, 14])
        return out

    def close(self) -> None:
        self.closed = True


class FakeEngineClient:
    """In-process stand-in for npu-encoder (/health, /embed, /search)."""

    def __init__(self) -> None:
        self.running: dict | None = None
        self.forced_spec: dict | None = None
        self.embed_calls: list[int] = []
        self.search_calls: list[tuple[int, int]] = []
        self.rerank_calls: list[list[int]] = []
        self.rerank_fail_times = 0
        self.rerank_error: Exception | None = None
        self.rerank_score_fn = None
        self.report_reranker = False
        self.ensure_calls = 0
        self.down = False

    @staticmethod
    def _health(spec: dict) -> dict:
        return {
            "ok": True,
            "service": "npu-encoder",
            "loaded": True,
            "model": spec["name"],
            "dim": int(spec["dim"]),
            "pid": 1234,
            "init_ms": 1.0,
        }

    def health(self, timeout=None):
        if self.down:
            return None
        return self.running

    def ensure(self, spec, **kwargs):
        self.ensure_calls += 1
        if self.down:
            raise EngineError("fake engine down")
        chosen = self.forced_spec or spec
        health = self._health(chosen)
        if self.report_reranker:
            health["reranker"] = {
                "loaded": True,
                "model": "Qwen3-Reranker-0.6B",
                "modes": 12,
                "init_ms": 1.0,
            }
            health["npu_contexts"] = 1
        self.running = health
        return self.running

    @staticmethod
    def _embed_ids(ids: list[int], dim: int) -> list[float]:
        acc = [0.0] * dim
        for tid in ids:
            for k in range(4):
                h = hashlib.blake2b(f"{tid}:{k}".encode("ascii"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % dim
                acc[idx] += 1.0 if (h[4] & 1) else -1.0
        norm = math.sqrt(sum(v * v for v in acc))
        if norm < 1e-12:
            acc[0] = 1.0
            norm = 1.0
        return [v / norm for v in acc]

    def embed(self, inputs, timeout=None):
        assert self.running is not None
        dim = int(self.running["dim"])
        self.embed_calls.append(len(inputs))
        return {
            "ok": True,
            "dim": dim,
            "count": len(inputs),
            "total_ms": 0.5,
            "npu_ms": 0.1,
            "host_ms": 0.4,
            "embeddings": [self._embed_ids(ids, dim) for ids in inputs],
        }

    def search(self, sidecar, ids, k, timeout=None):
        assert self.running is not None
        dim = int(self.running["dim"])
        self.search_calls.append((len(ids), int(k)))
        sdim, rows = vectors.read_sidecar(sidecar)
        if sdim != dim:
            raise EngineError(f"dim mismatch: {sdim} != {dim}", status=400)
        q = self._embed_ids([int(i) for i in ids], dim)
        scored = []
        for cid, blob in rows.items():
            vals = vectors.unpack_fp16(blob)
            dot = sum(a * b for a, b in zip(q, vals))
            scored.append((cid, dot))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return {
            "ok": True,
            "model": self.running["model"],
            "dim": dim,
            "count": len(rows),
            "k": int(k),
            "embed_ms": 0.5,
            "npu_ms": 0.1,
            "search_ms": 0.2,
            "total_ms": 0.9,
            "results": [{"id": cid, "score": s} for cid, s in scored[: int(k)]],
        }

    def rerank(self, inputs, timeout=None):
        assert self.running is not None
        self.rerank_calls.append([len(seq) for seq in inputs])
        if self.rerank_fail_times > 0:
            self.rerank_fail_times -= 1
            raise EngineError("transient rerank failure", status=500)
        if self.rerank_error is not None:
            raise self.rerank_error
        scores = []
        for seq in inputs:
            if self.rerank_score_fn is not None:
                scores.append(float(self.rerank_score_fn(seq)))
            else:
                scores.append(1.0 / (1.0 + float(sum(seq) % 97)))
        return {
            "ok": True,
            "model": "Qwen3-Reranker-0.6B",
            "count": len(inputs),
            "total_ms": 2.0,
            "npu_ms": 1.2,
            "host_ms": 0.8,
            "scores": scores,
            "logit_diffs": [(s - 0.5) * 8.0 for s in scores],
        }


def wait_until(pred, timeout: float = 8.0, interval: float = 0.02) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(interval)
    return bool(pred())


class RRFUnitTests(unittest.TestCase):
    def test_rrf_orders_and_merges(self) -> None:
        bm25 = [
            {"id": 1, "score": 5.0, "path": "a"},
            {"id": 2, "score": 4.0, "path": "b"},
        ]
        vec = [
            {"id": 2, "score": 0.9},
            {"id": 3, "score": 0.8},
        ]
        fused = rrf_fuse(bm25, vec, k=3, rrf_k=60)
        self.assertEqual([e["id"] for e in fused], [2, 1, 3])
        self.assertAlmostEqual(fused[0]["score"], 1 / 62 + 1 / 61)
        self.assertEqual(fused[0]["bm25_rank"], 2)
        self.assertEqual(fused[0]["vector_rank"], 1)
        self.assertEqual(fused[1]["bm25_rank"], 1)
        self.assertIsNone(fused[1]["vector_rank"])
        self.assertIsNone(fused[2]["bm25_rank"])
        self.assertEqual(len(rrf_fuse(bm25, vec, k=1, rrf_k=60)), 1)

    def test_rrf_dedupes_within_lists(self) -> None:
        bm25 = [{"id": 1, "score": 3.0}, {"id": 1, "score": 2.0}]
        vec = [{"id": 1, "score": 0.5}, {"id": 1, "score": 0.4}]
        fused = rrf_fuse(bm25, vec, k=5, rrf_k=60)
        self.assertEqual(len(fused), 1)
        self.assertAlmostEqual(fused[0]["score"], 2 / 61)


class RerankPackTests(unittest.TestCase):
    def test_pairs_longest_with_shortest_under_limit(self) -> None:
        inputs = [[1] * 100, [2] * 400, [3] * 200, [4] * 300]
        packed, order = _pack_rerank_inputs(inputs)
        self.assertEqual(order, [1, 0, 3, 2])
        self.assertEqual(packed, [inputs[1], inputs[0], inputs[3], inputs[2]])

    def test_longest_over_limit_stays_single(self) -> None:
        inputs = [[1] * 500, [2] * 20, [3] * 300]
        packed, order = _pack_rerank_inputs(inputs)
        self.assertEqual(order, [0, 2, 1])
        self.assertEqual(packed, [inputs[0], inputs[2], inputs[1]])

    def test_equal_lengths_keep_original_order(self) -> None:
        inputs = [[1] * 10, [2] * 10, [3] * 10]
        packed, order = _pack_rerank_inputs(inputs)
        self.assertEqual(order, [0, 1, 2])
        self.assertEqual(packed, inputs)


class FlushPolicyTests(unittest.TestCase):
    def test_progress_flush_uses_minimum_rows_and_fraction(self) -> None:
        self.assertFalse(_flush_due(15, 20, 0.1, 0.0))
        self.assertTrue(_flush_due(16, 20, 0.1, 0.0))
        # 5% of the current table size once the table is large.
        self.assertFalse(_flush_due(49, 1000, 0.1, 0.0))
        self.assertTrue(_flush_due(50, 1000, 0.1, 0.0))

    def test_time_flush_is_staleness_bound(self) -> None:
        self.assertFalse(_flush_due(1, 100000, 59.9, 0.0))
        self.assertTrue(_flush_due(1, 100000, 60.0, 0.0))

    def test_very_slow_rewrite_stretches_bound(self) -> None:
        # 8 s rewrite -> 80 s interval keeps flush I/O <=~10% of wall time.
        self.assertFalse(_flush_due(1, 100000, 60.0, 8.0))
        self.assertTrue(_flush_due(1, 100000, 80.0, 8.0))


class RerankPoolTests(unittest.TestCase):
    def test_narrows_pool_when_bm25_and_vector_top_agree(self) -> None:
        bm25 = [{"id": 7}, {"id": 8}]
        vec = [{"id": 7, "score": 0.90}, {"id": 8, "score": 0.75}, {"id": 9, "score": 0.1}]
        with mock.patch.dict(
            os.environ, {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANK_TOP": "20"}
        ):
            self.assertEqual(_rerank_pool_size(3, bm25, vec), 6)
            self.assertEqual(_rerank_pool_size(10, bm25, vec), 10)
            # Margin too small keeps the full pool.
            vec_close = [{"id": 7, "score": 0.90}, {"id": 8, "score": 0.80}]
            self.assertEqual(_rerank_pool_size(3, bm25, vec_close), 20)
            # Top ids differ -> keep full pool.
            vec_diff = [{"id": 8, "score": 0.90}, {"id": 7, "score": 0.50}]
            self.assertEqual(_rerank_pool_size(3, bm25, vec_diff), 20)
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            self.assertEqual(_rerank_pool_size(3, bm25, vec), 3)


class RerankCachePruneTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        self.store = Store(Path(self._tmp.name) / "idx" / "index.sqlite")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_default_cache_cap_is_10k(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("NPU_RAG_RERANK_CACHE_MAX", None)
            self.assertEqual(config.rerank_cache_max_entries(), 10000)

    def test_lru_prune_keeps_recent_and_bumps_hits(self) -> None:
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK_CACHE_MAX": "100"}):
            self.store.rerank_cache_put_many(
                [(f"k{i:03d}", 0.5, 0.1) for i in range(100)]
            )
            time.sleep(0.05)
            self.assertIn("k000", self.store.rerank_cache_get(["k000"]))
            time.sleep(0.05)
            self.store.rerank_cache_put_many([("k100", 0.6, 0.2)])
            self.assertEqual(self.store.rerank_cache_count(), 100)
            self.assertIn("k000", self.store.rerank_cache_get(["k000"]))
            self.assertNotIn("k001", self.store.rerank_cache_get(["k001"]))
            self.assertIn("k100", self.store.rerank_cache_get(["k100"]))

    def test_background_index_scan_prunes_cache(self) -> None:
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK_CACHE_MAX": "150"}):
            self.store.rerank_cache_put_many(
                [(f"old{i:03d}", 0.5, 0.1) for i in range(150)]
            )
        self.assertEqual(self.store.rerank_cache_count(), 150)
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK_CACHE_MAX": "100"}):
            indexer = Indexer(self.store, self.root)
            indexer.start()
            try:
                self.assertTrue(indexer.initial_ready.wait(8))
                wait_idle(indexer)
            finally:
                indexer.stop()
        self.assertEqual(self.store.rerank_cache_count(), 100)


class EmbeddingFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "ws"
        self.root.mkdir()
        self._env = mock.patch.dict(
            os.environ,
            {
                "NPU_RAG_HOME": str(self.base / "home"),
                "NPU_RAG_EMBED": "1",
                "NPU_RAG_EMBED_MODEL": "e5-small",
                "NPU_RAG_EMBED_BATCH_TOKENS": "120",
                "NPU_RAG_EMBED_BATCH_CHUNKS": "2",
                "NPU_RAG_EMBED_RETRY_SECONDS": "0.3",
                "NPU_RAG_ENGINE_URL": "http://127.0.0.1:1",
                "NPU_RAG_RERANK": "0",
            },
        )
        self._env.start()
        write(
            self.root / "docs" / "alpha.md",
            "# Alpha\n\n"
            "alpha omega zephyr nebula telemetry matrix\n"
            "The quantum encoder keeps vectors in a sidecar file next to sqlite.\n",
        )
        write(
            self.root / "docs" / "beta.md",
            "# Beta\n\n"
            "beta gamma delta glacier telescope observatory\n"
            "Quarterly financial report about gardening and bread recipes.\n",
        )
        write(
            self.root / "src" / "helper.py",
            "def parse_widget_configuration():\n"
            "    return {'alpha': 1, 'omega': 2}\n",
        )
        self.store = Store(config.db_path(self.root))
        self.tokenizer = FakeTokenizer()
        self.client = FakeEngineClient()
        self.service = EmbeddingService(
            self.store, self.root, client=self.client, tokenizer=self.tokenizer
        )
        self.indexer = Indexer(self.store, self.root, on_change=self.service.wake)
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(8))

    def tearDown(self) -> None:
        self.indexer.stop()
        self.service.stop()
        self.store.close()
        self._env.stop()
        self._tmp.cleanup()

    def wait_backfill(self, timeout: float = 8.0) -> None:
        ok = wait_until(
            lambda: self.service.coverage()[0] == self.service.coverage()[1]
            and self.service.coverage()[1] > 0
            and self.service.status()["phase"] == "idle",
            timeout,
        )
        self.assertTrue(ok, f"backfill timeout: {self.service.status()}")


class EmbeddingServiceTests(EmbeddingFixture):
    def test_backfill_sidecar_metadata_and_query(self) -> None:
        self.service.activate()
        self.wait_backfill()
        total = self.store.stats()["chunks"]
        self.assertGreaterEqual(total, 3)
        embedded, total_seen = self.service.coverage()
        self.assertEqual((embedded, total_seen), (total, total))
        # Sidecar and SQLite metadata agree with the e5 model.
        hdr = vectors.read_sidecar_header(config.vectors_path(self.root))
        self.assertEqual((hdr["version"], hdr["dim"], hdr["count"]), (vectors.VERSION, 384, total))
        self.assertEqual(read_meta(self.store, "embed_model"), "multilingual-e5-small")
        self.assertEqual(read_meta(self.store, "embed_dim"), "384")
        self.assertEqual(read_meta(self.store, "embed_version"), "1")
        self.assertEqual(read_meta(self.store, "embed_count"), str(total))
        self.assertEqual(set(vectors.read_sidecar_ids(config.vectors_path(self.root))), self.store.all_chunk_ids())
        # Doc chunks were tokenized with the e5 passage prefix.
        self.assertTrue(self.tokenizer.calls)
        self.assertTrue(all(c["prefix"] == "passage: " for c in self.tokenizer.calls))

        # Query path: tokenize with query prefix, call daemon /search, rank sidecar.
        res = self.service.search_vectors("alpha omega zephyr", k=3)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["model"], "multilingual-e5-small")
        self.assertEqual(res["dim"], 384)
        self.assertGreater(len(res["hits"]), 0)
        self.assertEqual(self.tokenizer.calls[-1]["prefix"], "query: ")
        top_id = res["hits"][0]["id"]
        rows = self.store.get_chunks_by_ids([top_id])
        self.assertIn("alpha", rows[top_id]["path"])
        # Path filter works in the vector stage.
        res_path = self.service.search_vectors("alpha omega zephyr", k=3, path_filter="docs/")
        self.assertTrue(res_path["ok"])
        self.assertTrue(all("docs/" in h["path"] for h in res_path["hits"]))
        # Hybrid search integrates BM25 + vector with RRF.
        out = do_search(self.store, self.indexer, "alpha omega", k=3, embedder=self.service)
        self.assertIn("hybrid BM25+vector RRF", out)
        self.assertIn("docs/alpha.md", out)
        self.assertIn("score=", out)

    def test_for_workspace_query_only_shares_tokenizer_and_handles_missing_sidecar(self) -> None:
        self.service.activate()
        self.wait_backfill()
        extra_root = self.base / "extra_ws"
        write(extra_root / "docs" / "gamma.md", "# Gamma\n\ngamma epsilon lambda\n")
        extra_store = Store(config.db_path(extra_root))
        indexer = Indexer(extra_store, extra_root)
        indexer.start()
        try:
            self.assertTrue(indexer.initial_ready.wait(8))
            wait_idle(indexer)
            extra_tok = FakeTokenizer()
            full_extra = EmbeddingService(
                extra_store, extra_root, client=self.client, tokenizer=extra_tok
            )
            full_extra.activate()
            self.assertTrue(
                wait_until(
                    lambda: full_extra.coverage()[0] == full_extra.coverage()[1] > 0
                    and full_extra.status()["phase"] == "idle",
                    8,
                ),
                full_extra.status(),
            )
            full_extra.stop()
            self.assertTrue(extra_tok.closed)
            extra_total = extra_store.stats()["chunks"]
            query_only = self.service.for_workspace(extra_store, extra_root)
            self.assertEqual(query_only.coverage(), (extra_total, extra_total))
            identity = query_only.vector_identity()
            self.assertEqual(identity["model"], "multilingual-e5-small")
            self.assertEqual(identity["dim"], 384)
            self.assertEqual(identity["version"], vectors.VERSION)
            self.assertEqual(identity["count"], extra_total)
            before = len(self.tokenizer.calls)
            res = query_only.search_vectors("gamma epsilon", k=2)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["model"], "multilingual-e5-small")
            self.assertTrue(res["hits"])
            self.assertEqual(len(self.tokenizer.calls), before + 1)
            self.assertEqual(self.tokenizer.calls[-1]["prefix"], "query: ")
            self.assertFalse(self.tokenizer.closed)
            hits = extra_store.get_chunks_by_ids([h["id"] for h in res["hits"]])
            top = hits[res["hits"][0]["id"]]
            self.assertIn("gamma", top["content"].lower())
            # Missing sidecar must surface "no vectors yet" even if SQLite meta says count > 0.
            config.vectors_path(extra_root).unlink()
            query_only_missing = self.service.for_workspace(extra_store, extra_root)
            res_missing = query_only_missing.search_vectors("gamma epsilon", k=2)
            self.assertFalse(res_missing["ok"])
            self.assertEqual(res_missing["error"], "no vectors yet")
            self.assertEqual(query_only_missing.coverage(), (0, extra_total))
            self.assertEqual(query_only_missing.vector_identity()["count"], 0)
        finally:
            indexer.stop()
            extra_store.close()

    def test_model_change_reembeds_all(self) -> None:
        self.service.activate()
        self.wait_backfill()
        total = self.store.stats()["chunks"]
        before = list(self.client.embed_calls)
        # Simulate the daemon now serving Qwen3 (dim 1024) instead of e5 (384).
        self.client.forced_spec = config.MODEL_SPECS["qwen3-embedding-0.6b"]
        self.service.wake()
        ok = wait_until(
            lambda: read_meta(self.store, "embed_model") == "Qwen3-Embedding-0.6B"
            and self.service.coverage() == (total, total)
            and self.service.status()["phase"] == "idle",
            8,
        )
        self.assertTrue(ok, self.service.status())
        self.assertEqual(read_meta(self.store, "embed_dim"), "1024")
        hdr = vectors.read_sidecar_header(config.vectors_path(self.root))
        self.assertEqual((hdr["dim"], hdr["count"]), (1024, total))
        self.assertEqual(len(self.client.embed_calls), len(before) + len(before))
        # Query works with the new model + query prefix.
        res = self.service.search_vectors("alpha omega", k=2)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["dim"], 1024)
        self.assertTrue(self.tokenizer.calls[-1]["prefix"].startswith("Instruct:"))

    def test_stale_vectors_pruned_after_index_update(self) -> None:
        self.service.activate()
        self.wait_backfill()
        (self.root / "docs" / "beta.md").unlink()
        write(
            self.root / "docs" / "gamma.md",
            "# Gamma\n\ngamma fresh symbol zephyr quartz\n",
        )
        self.indexer.trigger()
        self.assertTrue(wait_until(lambda: not self.indexer.snapshot()["busy"] and not self.indexer.snapshot()["pending"]))
        ok = wait_until(
            lambda: set(vectors.read_sidecar_ids(config.vectors_path(self.root)))
            == self.store.all_chunk_ids()
            and self.service.coverage()[0] == self.service.coverage()[1]
            and self.service.status()["phase"] == "idle",
            8,
        )
        self.assertTrue(ok, self.service.status())
        chunks = self.store.get_chunks_by_ids(sorted(self.store.all_chunk_ids()))
        self.assertTrue(any(c["path"] == "docs/gamma.md" for c in chunks.values()))
        self.assertFalse(any(c["path"] == "docs/beta.md" for c in chunks.values()))

    def test_lexical_fallback_when_engine_unavailable(self) -> None:
        self.client.down = True
        self.service.activate()
        ok = wait_until(lambda: self.service.status()["phase"] == "waiting", 5)
        self.assertTrue(ok, self.service.status())
        st = self.service.status()
        self.assertIn("fake engine down", st["last_error"] or "")
        out = do_search(self.store, self.indexer, "alpha omega", k=3, embedder=self.service)
        self.assertIn("BM25 lexical", out)
        self.assertIn("vectors 0/3", out)
        self.assertIn("docs/alpha.md", out)
        # When the engine appears later, the worker retries and backfills.
        self.client.down = False
        self.assertTrue(
            wait_until(
                lambda: self.service.coverage()[0] == self.service.coverage()[1] > 0
                and self.service.status()["phase"] == "idle",
                5,
            ),
            self.service.status(),
        )
        out2 = do_search(self.store, self.indexer, "alpha omega", k=3, embedder=self.service)
        self.assertIn("hybrid BM25+vector RRF", out2)
        self.assertIn("docs/alpha.md", out2)

    def test_backfill_flushes_sidecar_in_rare_batches(self) -> None:
        for i in range(12):
            write(
                self.root / "docs" / f"extra_{i}.md",
                f"# Extra {i}\n\nextra chunk {i} quota_{i} zar_{i} unique_{i}\n",
            )
        self.indexer.trigger()
        self.assertTrue(
            wait_until(
                lambda: not self.indexer.snapshot()["busy"]
                and not self.indexer.snapshot()["pending"]
                and self.store.stats()["chunks"] >= 12
            )
        )
        writes: list[int] = []
        orig_write = vectors.write_sidecar

        def counting_write(*args, **kwargs):
            writes.append(1)
            return orig_write(*args, **kwargs)

        with mock.patch.object(vectors, "write_sidecar", side_effect=counting_write):
            self.service.activate()
            self.wait_backfill()
        batches = len(self.client.embed_calls)
        self.assertGreaterEqual(batches, 5)
        # One initial empty sidecar write + a flush every 4 batches (plus tail).
        self.assertLessEqual(len(writes), 1 + (batches + 3) // 4)
        self.assertLess(len(writes), 1 + batches)
        hdr = vectors.read_sidecar_header(config.vectors_path(self.root))
        total = self.store.stats()["chunks"]
        self.assertEqual(hdr["count"], total)
        self.assertEqual(set(vectors.read_sidecar_ids(config.vectors_path(self.root))), self.store.all_chunk_ids())

    def test_vector_only_candidate_joined_from_sqlite(self) -> None:
        # Stub embedder returning a vector hit for a chunk absent from BM25 results.
        beta_chunk = None
        for cid, row in self.store.get_chunks_by_ids(sorted(self.store.all_chunk_ids())).items():
            if row["path"] == "docs/beta.md":
                beta_chunk = cid
                break
        self.assertIsNotNone(beta_chunk)

        class StubEmbedder:
            def activate(self):  # noqa: D401
                pass

            def search_vectors(self, query, k, path_filter=None):
                return {
                    "ok": True,
                    "hits": [{"id": beta_chunk, "score": 0.99}],
                    "model": "stub-model",
                    "dim": 8,
                    "count": 1,
                    "timings": {"engine_total_ms": 1.0},
                }

            def coverage(self):
                return (1, 4)

        out = do_search(self.store, self.indexer, "parse widget configuration", k=2, embedder=StubEmbedder())
        self.assertIn("hybrid BM25+vector RRF", out)
        self.assertIn("docs/beta.md", out)
        self.assertIn("vec 0.990 #1", out)
        self.assertIn("stub-model", out)


class RerankServiceTests(EmbeddingFixture):
    def enable_rerank(self) -> Path:
        rdir = self.base / "reranker"
        rdir.mkdir(exist_ok=True)
        patcher = mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANKER_DIR": str(rdir)},
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client.running = FakeEngineClient._health(config.MODEL_SPECS["e5-small"])
        return rdir

    def test_rerank_request_and_response(self) -> None:
        rdir = self.enable_rerank()
        res = self.service.rerank("alpha omega", ["first document", "second document"])
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["model"], "Qwen3-Reranker-0.6B")
        self.assertEqual(res["count"], 2)
        self.assertEqual(len(res["scores"]), 2)
        self.assertEqual(len(res["logit_diffs"]), 2)
        call = self.tokenizer.rerank_calls[-1]
        self.assertEqual(call["query"], "alpha omega")
        self.assertEqual(call["n"], 2)
        self.assertEqual(call["instruction"], config.RERANK_DEFAULT_INSTRUCTION)
        self.assertEqual(call["max_tokens"], 512)
        self.assertEqual(call["model_dir"], str(rdir))
        self.assertEqual(call["bucket_tokens"], 256)
        self.assertEqual(call["bucket_slack"], 32)
        self.assertEqual(len(self.client.rerank_calls), 1)
        self.assertIn("tokenize_ms", res["timings"])
        self.assertEqual(res["timings"]["engine_total_ms"], 2.0)
        self.assertEqual(res["timings"]["engine_npu_ms"], 1.2)
        self.assertEqual(res["timings"]["engine_host_ms"], 0.8)
        self.assertEqual(res["timings"]["cache_hits"], 0)
        self.assertEqual(res["timings"]["cache_misses"], 2)
        self.assertEqual(self.store.rerank_cache_count(), 2)

    def test_rerank_cache_hits_and_partial_misses(self) -> None:
        self.enable_rerank()
        first = self.service.rerank("alpha", ["doc one", "doc two"])
        self.assertTrue(first["ok"], first)
        self.assertEqual(len(self.client.rerank_calls), 1)

        again = self.service.rerank("alpha", ["doc one", "doc two"])
        self.assertTrue(again["ok"], again)
        self.assertEqual(len(self.client.rerank_calls), 1)  # no engine call
        self.assertEqual(again["scores"], first["scores"])
        self.assertEqual(again["logit_diffs"], first["logit_diffs"])
        self.assertEqual(again["timings"]["cache_hits"], 2)
        self.assertEqual(again["timings"]["cache_misses"], 0)
        self.assertEqual(self.store.rerank_cache_count(), 2)

        partial = self.service.rerank("alpha", ["doc one", "doc three"])
        self.assertTrue(partial["ok"], partial)
        self.assertEqual(len(self.client.rerank_calls), 2)
        self.assertEqual(len(self.client.rerank_calls[-1]), 1)  # only miss sent
        self.assertEqual(partial["scores"][0], first["scores"][0])
        self.assertEqual(partial["timings"]["cache_hits"], 1)
        self.assertEqual(partial["timings"]["cache_misses"], 1)
        self.assertEqual(self.store.rerank_cache_count(), 3)

    def test_rerank_packs_misses_by_length_and_restores_order(self) -> None:
        self.enable_rerank()
        self.client.rerank_score_fn = lambda seq: float(seq[0])

        def fake_encode(query, documents, **kwargs):
            out = []
            for doc in documents:
                n = int(doc[1:])
                out.append([100 + n] * n)
            return out

        self.tokenizer.encode_rerank = fake_encode
        docs = ["d100", "d400", "d200", "d300"]
        res = self.service.rerank("q", docs)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["scores"], [200.0, 500.0, 300.0, 400.0])
        self.assertEqual(self.client.rerank_calls[-1], [400, 100, 300, 200])

    def test_rerank_cache_lookup_feeds_search_batches_with_only_misses(self) -> None:
        self.enable_rerank()
        docs = ["doc one", "doc two", "doc three"]
        first = self.service.rerank("alpha", docs)
        self.assertTrue(first["ok"], first)
        lookup = self.service.rerank_cache_lookup(
            "alpha", ["doc one", "doc two", "doc three", "doc four"]
        )
        self.assertEqual(set(lookup["hits"]), {0, 1, 2})
        self.assertEqual(lookup["hits"][0][0], first["scores"][0])
        self.assertEqual(lookup["timings"]["cache_hits"], 3)
        self.assertEqual(lookup["timings"]["cache_misses"], 1)
        candidates = [
            {
                "id": i + 1,
                "path": "",
                "start_line": 1,
                "end_line": 1,
                "symbol": "",
                "content": doc,
                "score": 1.0 / (i + 1),
            }
            for i, doc in enumerate(["doc one", "doc two", "doc three", "doc four"])
        ]
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK_EARLY_EXIT": "0"}):
            chosen, info = _rerank_candidates(self.service, "alpha", candidates, k=2)
        self.assertTrue(info["applied"])
        self.assertEqual(info["count"], 4)
        self.assertEqual(info["timings"]["cache_hits"], 3)
        self.assertEqual(info["timings"]["cache_misses"], 1)
        self.assertEqual(len(self.client.rerank_calls), 2)
        self.assertEqual(len(self.client.rerank_calls[-1]), 1)  # only "doc four" miss
        self.assertEqual(len(chosen), 2)

    def test_rerank_cache_key_respects_model_inputs(self) -> None:
        self.enable_rerank()
        r1 = self.service.rerank("q", ["doc"])
        r1b = self.service.rerank("q", ["doc"])
        self.assertTrue(r1["ok"] and r1b["ok"])
        self.assertEqual(r1["scores"], r1b["scores"])
        self.assertEqual(len(self.client.rerank_calls), 1)
        self.assertEqual(r1b["timings"]["cache_hits"], 1)
        # Different instruction and max_tokens produce different keys -> misses.
        with mock.patch.dict(
            os.environ,
            {
                "NPU_RAG_RERANK_INSTRUCTION": "other instruction",
                "NPU_RAG_RERANK_MAX_TOKENS": "256",
            },
        ):
            r2 = self.service.rerank("q", ["doc"])
        self.assertTrue(r2["ok"], r2)
        self.assertEqual(len(self.client.rerank_calls), 2)
        self.assertEqual(r2["timings"]["cache_hits"], 0)
        # max_tokens < 512 disables the 256-token bucket packing.
        self.assertEqual(self.tokenizer.rerank_calls[-1]["bucket_tokens"], 0)

    def test_rerank_cache_disabled(self) -> None:
        self.enable_rerank()
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK_CACHE": "0"}):
            a = self.service.rerank("q", ["doc"])
            b = self.service.rerank("q", ["doc"])
        self.assertTrue(a["ok"] and b["ok"])
        self.assertEqual(len(self.client.rerank_calls), 2)
        self.assertEqual(self.store.rerank_cache_count(), 0)

    def test_rerank_respects_instruction_and_max_tokens(self) -> None:
        self.enable_rerank()
        with mock.patch.dict(
            os.environ,
            {
                "NPU_RAG_RERANK_INSTRUCTION": "custom task instruction",
                "NPU_RAG_RERANK_MAX_TOKENS": "128",
            },
        ):
            res = self.service.rerank("q", ["doc"])
        self.assertTrue(res["ok"], res)
        call = self.tokenizer.rerank_calls[-1]
        self.assertEqual(call["instruction"], "custom task instruction")
        self.assertEqual(call["max_tokens"], 128)
        self.assertLessEqual(len(self.tokenizer.rerank_calls), 1)

    def test_rerank_disabled_and_missing_dir(self) -> None:
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            res = self.service.rerank("q", ["doc"])
        self.assertFalse(res["ok"])
        self.assertIn("disabled", res["error"])
        self.assertEqual(self.tokenizer.rerank_calls, [])

        missing = self.base / "does-not-exist"
        with mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANKER_DIR": str(missing)},
        ):
            res = self.service.rerank("q", ["doc"])
        self.assertFalse(res["ok"])
        self.assertIn("not found", res["error"])

    def test_rerank_engine_without_reranker_4xx(self) -> None:
        self.enable_rerank()
        self.client.rerank_error = EngineError("reranker not loaded", status=400)
        res = self.service.rerank("q", ["doc"])
        self.assertFalse(res["ok"])
        self.assertIn("no reranker loaded", res["error"])
        self.assertEqual(self.client.ensure_calls, 0)

    def test_rerank_retries_after_5xx_with_ensure(self) -> None:
        self.enable_rerank()
        self.client.rerank_fail_times = 1
        self.client.report_reranker = True
        res = self.service.rerank("q", ["doc"])
        self.assertTrue(res["ok"], res)
        self.assertEqual(self.client.ensure_calls, 1)
        self.assertEqual(len(self.client.rerank_calls), 2)
        self.assertIn("ensure_ms", res["timings"])

        self.enable_rerank()
        self.client.rerank_fail_times = 1
        self.client.report_reranker = False
        res2 = self.service.rerank("q2", ["doc"])
        self.assertFalse(res2["ok"])
        self.assertIn("without reranker", res2["error"])


class SearchRerankTests(EmbeddingFixture):
    def _stub(self, mode: str = "ok"):
        rows = self.store.get_chunks_by_ids(sorted(self.store.all_chunk_ids()))
        by_path: dict[str, dict] = {}
        for cid, row in rows.items():
            by_path.setdefault(str(row["path"]), {"id": cid, "row": row})

        class StubEmbedder:
            def __init__(self) -> None:
                self.mode = mode
                self.rerank_calls: list[tuple[str, list[str]]] = []

            def activate(self):  # noqa: D401
                pass

            def coverage(self):
                return (len(rows), len(rows))

            def search_vectors(self, query, k, path_filter=None):
                hits = [
                    {"id": by_path["docs/alpha.md"]["id"], "score": 0.90},
                    {"id": by_path["src/helper.py"]["id"], "score": 0.80},
                ]
                return {
                    "ok": True,
                    "hits": hits,
                    "model": "stub-model",
                    "dim": 8,
                    "count": len(rows),
                    "timings": {"engine_total_ms": 1.0},
                }

            def rerank(self, query, documents):
                self.rerank_calls.append((query, list(documents)))
                if self.mode == "fail":
                    return {"ok": False, "error": "engine has no reranker loaded"}
                if self.mode == "raise":
                    raise RuntimeError("boom")
                scores = [
                    0.99 if "parse_widget_configuration" in doc else 0.01 for doc in documents
                ]
                return {
                    "ok": True,
                    "model": "StubReranker",
                    "scores": scores,
                    "logit_diffs": [float(s) for s in scores],
                    "timings": {"tokenize_ms": 1.5, "engine_total_ms": 12.0},
                }

        return StubEmbedder()

    def test_search_rerank_reorders_and_falls_back(self) -> None:
        query = "alpha omega zephyr parse_widget_configuration"
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "1"}):
            stub = self._stub("ok")
            out = do_search(self.store, self.indexer, query, k=2, embedder=stub)
            header = out.splitlines()[0]
            first_line = next(ln for ln in out.splitlines() if ln.startswith("1. "))
            self.assertIn("hybrid BM25+vector RRF", header)
            self.assertIn("rerank StubReranker", header)
            self.assertIn("src/helper.py", first_line)
            self.assertIn("score=0.9900", first_line)
            self.assertIn("rr #1", first_line)
            self.assertIn("rrf #", first_line)
            self.assertTrue(stub.rerank_calls)
            docs = stub.rerank_calls[-1][1]
            self.assertTrue(any("parse_widget_configuration" in d for d in docs))
            self.assertTrue(any("docs/alpha.md" in d for d in docs))

            stub.mode = "fail"
            out_fail = do_search(self.store, self.indexer, query, k=2, embedder=stub)
            header_fail = out_fail.splitlines()[0]
            self.assertIn("hybrid BM25+vector RRF", header_fail)
            self.assertIn("rerank unavailable: engine has no reranker loaded", header_fail)
            self.assertNotIn("rr #", out_fail)
            self.assertNotIn("score=0.9900", out_fail)

            stub.mode = "raise"
            out_raise = do_search(self.store, self.indexer, query, k=2, embedder=stub)
            self.assertIn("rerank unavailable: RuntimeError: boom", out_raise.splitlines()[0])
            self.assertIn("src/helper.py", out_raise)

        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            stub = self._stub("ok")
            out_off = do_search(self.store, self.indexer, query, k=2, embedder=stub)
            self.assertEqual(stub.rerank_calls, [])
            self.assertNotIn("rerank", out_off.splitlines()[0])


class RerankEarlyExitTests(unittest.TestCase):
    def _candidates(self, n: int) -> list[dict]:
        return [
            {
                "id": i + 1,
                "path": f"f{i}.py",
                "start_line": 1,
                "end_line": 2,
                "symbol": "",
                "content": f"doc {i}",
                "score": 1.0 / (i + 1),
            }
            for i in range(n)
        ]

    def _stub(self, scores_by_doc: dict[str, float], fail_second: bool = False):
        calls: list[list[str]] = []

        class Stub:
            def rerank(self, query, documents):
                calls.append(list(documents))
                if fail_second and len(calls) >= 2:
                    return {"ok": False, "error": "second batch failed"}
                scores = [
                    next((v for key, v in scores_by_doc.items() if key in doc), 0.0)
                    for doc in documents
                ]
                return {
                    "ok": True,
                    "model": "StubReranker",
                    "scores": scores,
                    "logit_diffs": [float(s) for s in scores],
                    "timings": {"engine_total_ms": 1.0},
                }

        return Stub(), calls

    def test_early_exit_when_top_is_confident(self) -> None:
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "1",
            "NPU_RAG_RERANK_EARLY_MIN_SCORE": "0.80",
            "NPU_RAG_RERANK_EARLY_MARGIN": "0.30",
        }
        docs = [f"doc {i}" for i in range(5)]
        scores = {docs[0]: 0.95, docs[1]: 0.10}
        stub, calls = self._stub(scores)
        with mock.patch.dict(os.environ, env):
            chosen, info = _rerank_candidates(stub, "q", self._candidates(5), k=2)
        self.assertTrue(info["applied"])
        self.assertTrue(info["early_exit"])
        self.assertEqual(info["count"], 2)
        self.assertEqual(info["pool"], 5)
        self.assertEqual([c["id"] for c in chosen], [1, 2])
        self.assertEqual(len(calls), 1)  # remaining 3 candidates skipped

    def test_cache_prefetch_confident_top_skips_npu(self) -> None:
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "1",
            "NPU_RAG_RERANK_EARLY_MIN_SCORE": "0.80",
            "NPU_RAG_RERANK_EARLY_MARGIN": "0.30",
        }
        lookups: list[list[str]] = []

        class Stub:
            def rerank_cache_lookup(self, query, documents):
                lookups.append(list(documents))
                return {
                    "hits": {0: (0.95, 4.0), 1: (0.10, -3.0)},
                    "timings": {"cache_hits": 2, "cache_misses": 3},
                }

            def rerank(self, query, documents):
                raise AssertionError("cache-confident top must not call NPU")

        with mock.patch.dict(os.environ, env):
            chosen, info = _rerank_candidates(Stub(), "q", self._candidates(5), k=2)
        self.assertEqual(len(lookups), 1)
        self.assertEqual(len(lookups[0]), 5)
        self.assertTrue(info["applied"])
        self.assertTrue(info["early_exit"])
        self.assertEqual(info["count"], 2)
        self.assertEqual([c["id"] for c in chosen], [1, 2])
        self.assertEqual(info["timings"]["cache_hits"], 2)
        self.assertEqual(info["timings"]["cache_misses"], 3)

    def test_cache_prefetch_batches_only_misses(self) -> None:
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "0",
        }
        calls: list[list[str]] = []

        class Stub:
            def rerank_cache_lookup(self, query, documents):
                return {
                    "hits": {0: (0.20, -2.0), 4: (0.25, -2.0)},
                    "timings": {"cache_hits": 2, "cache_misses": 3},
                }

            def rerank(self, query, documents):
                calls.append(list(documents))
                scores = []
                for doc in documents:
                    if "doc 1" in doc:
                        scores.append(0.95)
                    elif "doc 3" in doc:
                        scores.append(0.30)
                    else:
                        scores.append(0.10)
                return {
                    "ok": True,
                    "model": "StubReranker",
                    "scores": scores,
                    "logit_diffs": [float(s) for s in scores],
                    "timings": {"engine_total_ms": 1.0},
                }

        with mock.patch.dict(os.environ, env):
            chosen, info = _rerank_candidates(Stub(), "q", self._candidates(5), k=2)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[0]), 2)
        self.assertEqual(len(calls[1]), 1)
        self.assertTrue(all("doc 0" not in d for batch in calls for d in batch))
        self.assertTrue(all("doc 4" not in d for batch in calls for d in batch))
        self.assertEqual([c["id"] for c in chosen], [2, 4])
        self.assertEqual(info["count"], 5)
        self.assertEqual(info["timings"]["cache_hits"], 2)
        self.assertEqual(info["timings"]["cache_misses"], 3)

    def test_continues_when_margin_is_small_or_disabled(self) -> None:
        docs = [f"doc {i}" for i in range(5)]
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "1",
            "NPU_RAG_RERANK_EARLY_MIN_SCORE": "0.80",
            "NPU_RAG_RERANK_EARLY_MARGIN": "0.30",
        }
        stub, calls = self._stub({docs[0]: 0.95, docs[1]: 0.90})
        with mock.patch.dict(os.environ, env):
            _, info = _rerank_candidates(stub, "q", self._candidates(5), k=2)
        self.assertFalse(info["early_exit"])
        self.assertEqual(info["count"], 5)
        self.assertEqual(len(calls), 3)  # 2 + 2 + 1

        env_off = dict(env, NPU_RAG_RERANK_EARLY_EXIT="0")
        stub2, calls2 = self._stub({docs[0]: 0.99, docs[1]: 0.01})
        with mock.patch.dict(os.environ, env_off):
            _, info2 = _rerank_candidates(stub2, "q", self._candidates(5), k=2)
        self.assertFalse(info2["early_exit"])
        self.assertEqual(len(calls2), 3)

    def test_early_exit_not_taken_when_k_exceeds_batch(self) -> None:
        docs = [f"doc {i}" for i in range(5)]
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "1",
            "NPU_RAG_RERANK_EARLY_MIN_SCORE": "0.80",
            "NPU_RAG_RERANK_EARLY_MARGIN": "0.30",
        }
        stub, calls = self._stub({docs[0]: 0.99, docs[1]: 0.01})
        with mock.patch.dict(os.environ, env):
            chosen, info = _rerank_candidates(stub, "q", self._candidates(5), k=3)
        # First batch has only 2 scored (< k=3) -> must score more.
        self.assertGreaterEqual(info["count"], 3)
        self.assertEqual(len(chosen), 3)
        self.assertGreaterEqual(len(calls), 2)

    def test_batch_failure_falls_back_to_rrf(self) -> None:
        docs = [f"doc {i}" for i in range(5)]
        env = {
            "NPU_RAG_RERANK": "1",
            "NPU_RAG_RERANK_BATCH": "2",
            "NPU_RAG_RERANK_EARLY_EXIT": "0",
        }
        stub, calls = self._stub({docs[0]: 0.95}, fail_second=True)
        with mock.patch.dict(os.environ, env):
            chosen, info = _rerank_candidates(stub, "q", self._candidates(5), k=2)
        self.assertFalse(info["applied"])
        self.assertIn("second batch failed", info["error"])
        self.assertEqual(len(calls), 2)
        self.assertEqual([c["id"] for c in chosen], [1, 2])
        self.assertNotIn("rerank_score", chosen[0])


def read_meta(store: Store, key: str) -> str | None:
    return store.meta_get(key)


if __name__ == "__main__":
    unittest.main()
