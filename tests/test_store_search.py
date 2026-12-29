from __future__ import annotations

import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from _helpers import write

from npu_rag_mcp.indexer import Indexer, _git_status_changed
from npu_rag_mcp.search import do_search, query_terms
from npu_rag_mcp.store import Store


class WorkspaceFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        write(
            self.root / "src" / "model_loader.py",
            "class ModelLoader:\n"
            "    def load_model(self, path):\n"
            "        return path\n\n"
            "def compute_budget(total, used):\n"
            "    return total - used\n",
        )
        write(
            self.root / "docs" / "guide.md",
            "# Guide\n\n"
            "The unified int4 MoE kernel keeps weight budget on the NPU.\n"
            "Check rag_status for indexing progress.\n",
        )
        write(self.root / "src" / "other.py", "def unrelated_helper():\n    return 42\n")
        write(self.root / "node_modules" / "pkg" / "index.js", "function ignoredNoise() {}\n")
        write(self.root / "assets" / "logo.png", "\x00\x01binary data load_model")
        self.db = Path(self._tmp.name) / "idx" / "index.sqlite"
        self.store = Store(self.db)
        self.indexer = Indexer(self.store, self.root)
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))

    def tearDown(self) -> None:
        self.indexer.stop()
        self.store.close()
        self._tmp.cleanup()


class SearchTests(WorkspaceFixture):
    def test_query_terms_filters_stopwords(self) -> None:
        self.assertEqual(query_terms("how to load the model"), ["load", "model"])
        self.assertEqual(query_terms("как загрузить модель"), ["загрузить", "модель"])

    def test_basic_search(self) -> None:
        out = do_search(self.store, self.indexer, "load model")
        self.assertIn("src/model_loader.py", out)
        self.assertIn("1. ", out)

    def test_camel_case_query_matches_snake_case(self) -> None:
        out = do_search(self.store, self.indexer, "loadModel")
        self.assertIn("src/model_loader.py", out)

    def test_path_filter(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", path="docs/")
        self.assertIn("docs/guide.md", out)
        out_none = do_search(self.store, self.indexer, "weight budget", path="src/")
        self.assertNotIn("docs/guide.md", out_none)

    def test_ignored_dirs_and_binaries(self) -> None:
        self.assertEqual(self.store.search_bm25(["ignoredNoise"], 5), [])
        self.assertEqual(self.store.search_bm25(["binary"], 5), [])
        self.assertEqual(self.store.stats()["files"], 3)

    def test_symbol_in_result(self) -> None:
        out = do_search(self.store, self.indexer, "compute_budget")
        self.assertIn("def compute_budget", out)

    def test_no_results_message(self) -> None:
        out = do_search(self.store, self.indexer, "zzzznonexistentterm")
        self.assertIn("No lexical matches", out)


class IncrementalTests(WorkspaceFixture):
    def test_modify_add_delete(self) -> None:
        write(self.root / "src" / "other.py", "def unrelated_helper():\n    return 43\ndef fresh_symbol_xyz():\n    return 1\n")
        write(self.root / "src" / "new_file.py", "def brand_new_thing():\n    pass\n")
        (self.root / "src" / "model_loader.py").unlink()
        self.indexer.trigger()
        time.sleep(0.2)
        deadline = time.time() + 10
        while time.time() < deadline:
            if not self.indexer.snapshot()["busy"] and not self.indexer.snapshot()["pending"]:
                break
            time.sleep(0.05)
        self.assertNotIn("src/model_loader.py", do_search(self.store, self.indexer, "load model"))
        out = do_search(self.store, self.indexer, "fresh_symbol_xyz")
        self.assertIn("src/other.py", out)
        out = do_search(self.store, self.indexer, "brand_new_thing")
        self.assertIn("src/new_file.py", out)

    def test_scope_paths(self) -> None:
        write(self.root / "docs" / "guide.md", "# Guide\n\nupdated docs token quuxbar\n")
        write(self.root / "src" / "other.py", "def unrelated_helper():\n    return 44\ndef skipped_scope_token():\n    return 0\n")
        self.indexer.trigger(paths=["docs"])
        time.sleep(0.2)
        deadline = time.time() + 10
        while time.time() < deadline:
            snap = self.indexer.snapshot()
            if not snap["busy"] and not snap["pending"]:
                break
            time.sleep(0.05)
        self.assertIn("docs/guide.md", do_search(self.store, self.indexer, "quuxbar"))
        # src/other.py was outside the requested scope -> unchanged in index.
        self.assertEqual(self.store.search_bm25(["skipped_scope_token"], 5), [])


class LiveReindexTests(WorkspaceFixture):
    def test_search_refreshes_modified_file_before_query(self) -> None:
        write(
            self.root / "src" / "other.py",
            "def unrelated_helper():\n    return 45\n"
            "def instant_live_token():\n    return 1\n",
        )
        with mock.patch.dict(
            os.environ, {"NPU_RAG_LIVE_REINDEX_COOLDOWN": "0"}
        ), mock.patch(
            "npu_rag_mcp.indexer._git_status_changed",
            return_value=["src/other.py"],
        ):
            out = do_search(self.store, self.indexer, "instant_live_token")
        self.assertIn("src/other.py", out)

    def test_search_refreshes_deleted_file_before_query(self) -> None:
        (self.root / "src" / "other.py").unlink()
        with mock.patch.dict(
            os.environ, {"NPU_RAG_LIVE_REINDEX_COOLDOWN": "0"}
        ), mock.patch(
            "npu_rag_mcp.indexer._git_status_changed",
            return_value=["src/other.py"],
        ):
            out = do_search(self.store, self.indexer, "unrelated_helper")
        self.assertNotIn("src/other.py", out)

    def test_large_change_set_wakes_background_worker(self) -> None:
        paths = []
        for i in range(4):
            rel = f"src/live_extra_{i}.py"
            write(self.root / rel, f"def live_extra_symbol_{i}():\n    return {i}\n")
            paths.append(rel)
        with mock.patch.dict(
            os.environ, {"NPU_RAG_LIVE_REINDEX_COOLDOWN": "0"}
        ), mock.patch(
            "npu_rag_mcp.indexer._git_status_changed", return_value=paths
        ), mock.patch.object(self.indexer, "trigger") as trigger:
            res = self.indexer.refresh_for_search()
        self.assertTrue(res["background"])
        self.assertEqual(res["updated"], 0)
        trigger.assert_called_once_with()
        self.assertEqual(self.store.search_bm25(["live_extra_symbol_0"], 5), [])

    def test_git_status_parsing_and_timeout_fallback(self) -> None:
        (self.root / ".git").mkdir()
        proc = subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout=b" M src/other.py\x00?? docs/new.md\x00 D src/old.py\x00",
        )
        with mock.patch("npu_rag_mcp.indexer.subprocess.run", return_value=proc):
            paths = _git_status_changed(self.root, 0.08)
        self.assertEqual(paths, ["src/other.py", "docs/new.md", "src/old.py"])
        with mock.patch(
            "npu_rag_mcp.indexer.subprocess.run",
            side_effect=subprocess.TimeoutExpired("git", 0.08),
        ):
            self.assertIsNone(_git_status_changed(self.root, 0.08))
        with mock.patch(
            "npu_rag_mcp.indexer._git_status_changed", return_value=None
        ):
            out = do_search(self.store, self.indexer, "load model")
        self.assertIn("src/model_loader.py", out)

    def test_git_status_filters_skip_dirs_binaries_and_directory_paths(self) -> None:
        (self.root / ".git").mkdir()
        proc = subprocess.CompletedProcess(
            args=["git"],
            returncode=0,
            stdout=(
                b" M build/generated.py\x00"
                b"?? node_modules/pkg/index.js\x00"
                b"?? assets/logo.png\x00"
                b"?? src/newdir/\x00"
                b" M src/other.py\x00"
            ),
        )
        with mock.patch("npu_rag_mcp.indexer.subprocess.run", return_value=proc):
            paths = _git_status_changed(self.root, 0.08)
        self.assertEqual(paths, ["src/other.py"])


if __name__ == "__main__":
    unittest.main()
