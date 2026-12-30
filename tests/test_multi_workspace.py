from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _helpers import wait_idle, write

from npu_rag_mcp import config
from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.mcp import RAGServer
from npu_rag_mcp.search import WorkspaceSource, do_search, rrf_fuse_multi
from npu_rag_mcp.store import Store


def _chunk_id(store: Store, path: str) -> int:
    rows = store.get_chunks_by_ids(sorted(store.all_chunk_ids()))
    for cid, row in rows.items():
        if row["path"] == path:
            return cid
    raise AssertionError(f"no chunk for {path}")


class RRFMultiUnitTests(unittest.TestCase):
    def test_rrf_fuse_multi_namespaces_local_ids(self) -> None:
        groups = [
            ([{"id": 1, "score": 5.0}], [{"id": 1, "score": 0.9}]),
            (
                [{"id": 1, "score": 4.0}],
                [{"id": 2, "score": 0.8}, {"id": 3, "score": 0.5}],
            ),
        ]
        fused = rrf_fuse_multi(groups, k=10, rrf_k=60)
        by_key = {(e["source"], e["id"]): e for e in fused}
        self.assertEqual(set(by_key), {(0, 1), (1, 1), (1, 2), (1, 3)})
        self.assertAlmostEqual(by_key[(0, 1)]["score"], 2 / 61)
        self.assertAlmostEqual(by_key[(1, 1)]["score"], 1 / 61)
        self.assertAlmostEqual(by_key[(1, 2)]["score"], 1 / 61)
        self.assertAlmostEqual(by_key[(1, 3)]["score"], 1 / 62)
        self.assertEqual(by_key[(1, 1)]["bm25_rank"], 1)
        self.assertIsNone(by_key[(1, 1)]["vector_rank"])
        self.assertEqual(by_key[(1, 3)]["vector_rank"], 2)
        self.assertEqual(fused[0]["source"], 0)
        self.assertEqual(len(rrf_fuse_multi(groups, k=1, rrf_k=60)), 1)


class MultiWorkspaceSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self._env = mock.patch.dict(
            os.environ,
            {
                "NPU_RAG_HOME": str(self.home),
                "NPU_RAG_EMBED": "0",
                "NPU_RAG_RERANK": "0",
            },
        )
        self._env.start()
        self.ws_a = self.base / "alpha_ws"
        self.ws_b = self.base / "beta_ws"
        write(
            self.ws_a / "src" / "alpha.py",
            "def alpha_crossproj():\n    return 'crossprojtoken'\n",
        )
        write(
            self.ws_a / "docs" / "alpha.md",
            "# Alpha\n\nsharedtoken weight budget alpha guide\n",
        )
        write(
            self.ws_b / "src" / "beta.py",
            "def beta_crossproj():\n    return 'crossprojtoken'\n",
        )
        write(
            self.ws_b / "docs" / "beta.md",
            "# Beta\n\nsharedtoken weight budget beta guide\n",
        )
        self.store_a, self.indexer_a = self._index(self.ws_a)
        self.store_b, self.indexer_b = self._index(self.ws_b)

    def _index(self, root: Path) -> tuple[Store, Indexer]:
        store = Store(config.db_path(root))
        indexer = Indexer(store, root)
        indexer.start()
        self.assertTrue(indexer.initial_ready.wait(10))
        wait_idle(indexer)
        return store, indexer

    def tearDown(self) -> None:
        for indexer in (self.indexer_a, self.indexer_b):
            indexer.stop()
        for store in (self.store_a, self.store_b):
            store.close()
        self._env.stop()
        self._tmp.cleanup()

    def test_lexical_merge_namespaces_ids_and_tags_workspaces(self) -> None:
        # Both stores have local chunk id 1 for their top result; the merge must not collapse them.
        out = do_search(
            self.store_a,
            self.indexer_a,
            "crossprojtoken",
            k=4,
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
        )
        header = out.splitlines()[0]
        self.assertIn("BM25 lexical (AND)", header)
        self.assertIn("workspaces=2 (alpha_ws, beta_ws)", header)
        self.assertIn("2 result(s)", header)
        lines = out.splitlines()
        self.assertTrue(any("[alpha_ws] src/alpha.py" in line for line in lines), out)
        self.assertTrue(any("[beta_ws] src/beta.py" in line for line in lines), out)

    def test_lexical_merge_path_filter_and_notes(self) -> None:
        out = do_search(
            self.store_a,
            self.indexer_a,
            "sharedtoken",
            k=4,
            path="docs/",
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
            notes=["custom-note"],
        )
        lines = out.splitlines()
        self.assertEqual(lines[1], "note: custom-note")
        self.assertIn("[alpha_ws] docs/alpha.md", out)
        self.assertIn("[beta_ws] docs/beta.md", out)
        self.assertNotIn("src/alpha.py", out)
        self.assertNotIn("src/beta.py", out)
        self.assertIn('path~"docs/"', lines[0])

    def test_path_filter_workspace_label_prefix_selects_one_workspace(self) -> None:
        out = do_search(
            self.store_a,
            self.indexer_a,
            "sharedtoken",
            k=4,
            path="beta_ws/docs/",
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
        )
        lines = out.splitlines()
        self.assertIn("workspaces=1 (beta_ws)", lines[0])
        self.assertIn('path~"beta_ws/docs/"', lines[0])
        self.assertIn("[beta_ws] docs/beta.md", out)
        self.assertNotIn("alpha_ws", out)
        self.assertNotIn("docs/alpha.md", out)
        # Backslashes and a bare workspace label are accepted too.
        out2 = do_search(
            self.store_a,
            self.indexer_a,
            "sharedtoken",
            k=4,
            path="beta_ws\\docs\\",
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
        )
        self.assertIn("[beta_ws] docs/beta.md", out2)
        self.assertNotIn("alpha_ws", out2)
        out3 = do_search(
            self.store_a,
            self.indexer_a,
            "crossprojtoken",
            k=4,
            path="beta_ws",
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
        )
        self.assertIn("[beta_ws] src/beta.py", out3)
        self.assertNotIn("alpha_ws", out3)

    def test_hybrid_label_path_filter_strips_prefix_for_vectors(self) -> None:
        id_a = _chunk_id(self.store_a, "src/alpha.py")
        id_b = _chunk_id(self.store_b, "src/beta.py")

        class StubEmbedder:
            def __init__(self, hits: list[dict]) -> None:
                self.hits = hits
                self.calls: list[str | None] = []

            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (len(self.hits), len(self.hits))

            def search_vectors(self, query, k, path_filter=None):
                self.calls.append(path_filter)
                return {
                    "ok": True,
                    "hits": list(self.hits),
                    "model": "stub-model",
                    "dim": 8,
                    "count": len(self.hits),
                    "timings": {},
                }

        primary = StubEmbedder([{"id": id_a, "score": 0.9}])
        extra = StubEmbedder([{"id": id_b, "score": 0.9}])
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            out = do_search(
                self.store_a,
                self.indexer_a,
                "crossprojtoken",
                k=2,
                path="beta_ws/src/",
                embedder=primary,
                extra_sources=[
                    WorkspaceSource(root=self.ws_b, store=self.store_b, embedder=extra)
                ],
            )
        self.assertIn("workspaces=1 (beta_ws)", out.splitlines()[0])
        self.assertIn("[beta_ws] src/beta.py", out)
        self.assertNotIn("alpha_ws", out)
        self.assertEqual(primary.calls, [])
        self.assertEqual(extra.calls, ["src/"])

    def test_lexical_merge_no_results_message(self) -> None:
        out = do_search(
            self.store_a,
            self.indexer_a,
            "zzzznonexistentterm",
            k=4,
            extra_sources=[WorkspaceSource(root=self.ws_b, store=self.store_b)],
        )
        self.assertIn("No lexical matches", out)
        self.assertIn("across the searched workspaces", out)
        self.assertIn("workspaces=2", out.splitlines()[0])

    def test_hybrid_shared_rrf_and_single_rerank_across_workspaces(self) -> None:
        id_a = _chunk_id(self.store_a, "src/alpha.py")
        id_b = _chunk_id(self.store_b, "src/beta.py")

        class StubEmbedder:
            def __init__(self, hits: list[dict], error: str | None = None) -> None:
                self.hits = hits
                self.error = error
                self.calls = 0
                self.rerank_calls: list[tuple[str, list[str]]] = []

            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (len(self.hits), len(self.hits)) if not self.error else (0, 1)

            def search_vectors(self, query, k, path_filter=None):
                self.calls += 1
                if self.error:
                    return {
                        "ok": False,
                        "hits": [],
                        "error": self.error,
                        "model": "",
                        "count": 0,
                    }
                return {
                    "ok": True,
                    "hits": list(self.hits),
                    "model": "stub-model",
                    "dim": 8,
                    "count": len(self.hits),
                    "timings": {"engine_total_ms": 1.0},
                }

            def rerank(self, query, documents):
                self.rerank_calls.append((query, list(documents)))
                scores = [0.99 if "beta_ws" in doc else 0.01 for doc in documents]
                return {
                    "ok": True,
                    "model": "StubReranker",
                    "scores": scores,
                    "logit_diffs": scores,
                    "timings": {"tokenize_ms": 1.0, "engine_total_ms": 5.0},
                }

        primary = StubEmbedder([{"id": id_a, "score": 0.9}])
        extra = StubEmbedder([{"id": id_b, "score": 0.9}])
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "1"}):
            out = do_search(
                self.store_a,
                self.indexer_a,
                "crossprojtoken",
                k=2,
                embedder=primary,
                extra_sources=[
                    WorkspaceSource(root=self.ws_b, store=self.store_b, embedder=extra)
                ],
            )
        lines = out.splitlines()
        header = lines[0]
        self.assertIn("hybrid BM25+vector RRF", header)
        self.assertIn("workspaces=2 (alpha_ws, beta_ws)", header)
        self.assertIn("rerank StubReranker 2→2", header)
        self.assertIn("vectors 2/2 stub-model", header)
        first = next(line for line in lines if line.startswith("1. "))
        second = next(line for line in lines if line.startswith("2. "))
        # Shared rerank reorders across workspaces; both local id=1 chunks survive.
        self.assertIn("[beta_ws] src/beta.py", first)
        self.assertIn("[alpha_ws] src/alpha.py", second)
        self.assertEqual(primary.calls, 1)
        self.assertEqual(extra.calls, 1)
        self.assertEqual(len(primary.rerank_calls), 1)
        self.assertEqual(extra.rerank_calls, [])
        docs = primary.rerank_calls[0][1]
        self.assertEqual(len(docs), 2)
        self.assertTrue(any(doc.startswith("alpha_ws\n") for doc in docs), docs)
        self.assertTrue(any(doc.startswith("beta_ws\n") for doc in docs), docs)

    def test_preflight_skips_incompatible_extra_without_search_call(self) -> None:
        id_a = _chunk_id(self.store_a, "src/alpha.py")

        class PrimaryStub:
            def __init__(self) -> None:
                self.calls = 0

            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (1, 1)

            def vector_identity(self) -> dict:
                return {
                    "model": "Qwen3-Embedding-0.6B",
                    "dim": 1024,
                    "version": 1,
                    "count": 1,
                }

            def search_vectors(self, query, k, path_filter=None):
                self.calls += 1
                return {
                    "ok": True,
                    "hits": [{"id": id_a, "score": 0.9}],
                    "model": "Qwen3-Embedding-0.6B",
                    "dim": 1024,
                    "count": 1,
                    "timings": {},
                }

        class IncompatibleExtra:
            def __init__(self, info: dict) -> None:
                self.info = info
                self.calls = 0

            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (1, 1)

            def vector_identity(self) -> dict:
                return dict(self.info)

            def search_vectors(self, query, k, path_filter=None):
                self.calls += 1
                raise AssertionError("incompatible extra must not be searched")

        primary = PrimaryStub()
        wrong_model = IncompatibleExtra(
            {"model": "multilingual-e5-small", "dim": 384, "version": 1, "count": 1}
        )
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            out = do_search(
                self.store_a,
                self.indexer_a,
                "crossprojtoken",
                k=4,
                embedder=primary,
                extra_sources=[
                    WorkspaceSource(
                        root=self.ws_b, store=self.store_b, embedder=wrong_model
                    )
                ],
            )
        self.assertIn("model mismatch", out)
        self.assertIn("workspace=multilingual-e5-small (384d)", out)
        self.assertEqual(wrong_model.calls, 0)
        self.assertEqual(primary.calls, 1)
        self.assertIn("[alpha_ws] src/alpha.py", out)
        self.assertIn("[beta_ws] src/beta.py", out)

        wrong_version = IncompatibleExtra(
            {"model": "Qwen3-Embedding-0.6B", "dim": 1024, "version": 999, "count": 1}
        )
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            out2 = do_search(
                self.store_a,
                self.indexer_a,
                "crossprojtoken",
                k=4,
                embedder=primary,
                extra_sources=[
                    WorkspaceSource(
                        root=self.ws_b, store=self.store_b, embedder=wrong_version
                    )
                ],
            )
        self.assertIn("sidecar version mismatch", out2)
        self.assertEqual(wrong_version.calls, 0)
        self.assertIn("[beta_ws] src/beta.py", out2)

    def test_hybrid_survives_vector_error_in_one_workspace(self) -> None:
        id_a = _chunk_id(self.store_a, "src/alpha.py")

        class PrimaryStub:
            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (1, 1)

            def search_vectors(self, query, k, path_filter=None):
                return {
                    "ok": True,
                    "hits": [{"id": id_a, "score": 0.9}],
                    "model": "stub-model",
                    "dim": 8,
                    "count": 1,
                    "timings": {},
                }

        class ErrorStub:
            def activate(self) -> None:
                pass

            def coverage(self) -> tuple[int, int]:
                return (0, 1)

            def search_vectors(self, query, k, path_filter=None):
                return {
                    "ok": False,
                    "hits": [],
                    "error": "model changed: vectors=old, engine=new",
                    "model": "",
                    "count": 0,
                }

        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            out = do_search(
                self.store_a,
                self.indexer_a,
                "crossprojtoken",
                k=4,
                embedder=PrimaryStub(),
                extra_sources=[
                    WorkspaceSource(root=self.ws_b, store=self.store_b, embedder=ErrorStub())
                ],
            )
        lines = out.splitlines()
        self.assertIn("hybrid BM25+vector RRF", lines[0])
        self.assertIn("workspaces=2 (alpha_ws, beta_ws)", lines[0])
        self.assertTrue(
            any("note: beta_ws: vector unavailable" in line for line in lines), out
        )
        self.assertIn("[alpha_ws] src/alpha.py", out)
        self.assertIn("[beta_ws] src/beta.py", out)


class MCPExtraWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self._env = mock.patch.dict(
            os.environ,
            {
                "NPU_RAG_HOME": str(self.home),
                "NPU_RAG_EMBED": "0",
                "NPU_RAG_RERANK": "0",
                "NPU_RAG_LIVE_REINDEX": "0",
            },
        )
        self._env.start()
        self.ws_a = self.base / "alpha_ws"
        self.ws_b = self.base / "beta_ws"
        self.ws_unindexed = self.base / "unindexed_ws"
        write(
            self.ws_a / "src" / "alpha.py",
            "def alpha_crossproj():\n    return 'crossprojtoken'\n",
        )
        write(
            self.ws_b / "src" / "beta.py",
            "def beta_crossproj():\n    return 'crossprojtoken'\n",
        )
        write(self.ws_unindexed / "src" / "gamma.py", "def gamma_crossproj():\n    pass\n")
        # Pre-index only ws_b, under the same NPU_RAG_HOME.
        store_b = Store(config.db_path(self.ws_b))
        indexer_b = Indexer(store_b, self.ws_b)
        indexer_b.start()
        self.assertTrue(indexer_b.initial_ready.wait(10))
        wait_idle(indexer_b)
        indexer_b.stop()
        store_b.close()
        self.server = RAGServer(self.ws_a)
        self.assertTrue(self.server.indexer.initial_ready.wait(10))
        wait_idle(self.server.indexer)

    def tearDown(self) -> None:
        self.server.close()
        self._env.stop()
        self._tmp.cleanup()

    def test_tool_search_extra_workspaces_skips_invalid_with_notes(self) -> None:
        out = self.server.tool_search(
            {
                "query": "crossprojtoken",
                "k": 4,
                "extra_workspaces": [
                    str(self.ws_b),
                    str(self.ws_a),
                    str(self.ws_b),
                    str(self.ws_unindexed),
                    str(self.base / "missing_ws"),
                ],
            }
        )
        lines = out.splitlines()
        self.assertIn("workspaces=2 (alpha_ws, beta_ws)", lines[0])
        self.assertIn("[alpha_ws] src/alpha.py", out)
        self.assertIn("[beta_ws] src/beta.py", out)
        self.assertIn(f"note: skipped {self.ws_a}: already the current workspace", lines)
        self.assertIn(f"note: skipped {self.ws_b}: duplicate extra workspace", lines)
        self.assertIn(
            f"note: skipped {self.ws_unindexed}: no index yet", "\n".join(lines)
        )
        self.assertIn(f"note: skipped {self.base / 'missing_ws'}: directory not found", lines)

    def test_tool_search_extra_workspaces_cap_and_validation(self) -> None:
        with mock.patch.object(config, "MAX_EXTRA_WORKSPACES", 1):
            out = self.server.tool_search(
                {
                    "query": "crossprojtoken",
                    "k": 4,
                    "extra_workspaces": [str(self.ws_b), str(self.ws_unindexed)],
                }
            )
        self.assertIn("only the first 1 extra workspaces are searched", out)
        self.assertIn("[beta_ws] src/beta.py", out)
        with self.assertRaises(ValueError):
            self.server.tool_search(
                {"query": "crossprojtoken", "extra_workspaces": [123]}
            )


if __name__ == "__main__":
    unittest.main()
