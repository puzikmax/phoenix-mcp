from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from _helpers import write

from npu_rag_mcp.indexer import Indexer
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


if __name__ == "__main__":
    unittest.main()
