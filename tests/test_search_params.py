"""Stage 3.1: rag_search parameters (mode/min_score/glob/max_chars)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _helpers import write

from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.search import do_search
from npu_rag_mcp.store import Store


class ParamsFixture(unittest.TestCase):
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
        self.db = Path(self._tmp.name) / "idx" / "index.sqlite"
        self.store = Store(self.db)
        self.indexer = Indexer(self.store, self.root)
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))

    def tearDown(self) -> None:
        self.indexer.stop()
        self.store.close()
        self._tmp.cleanup()


class SearchParamTests(ParamsFixture):
    def test_mode_lexical_skips_vectors(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", mode="lexical")
        self.assertIn("BM25 lexical", out)
        self.assertIn("docs/guide.md", out)

    def test_mode_semantic_without_embedder_falls_back(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", mode="semantic")
        self.assertIn("semantic mode: vector search unavailable, fell back to BM25", out)
        self.assertIn("docs/guide.md", out)

    def test_mode_hybrid_is_default(self) -> None:
        out_default = do_search(self.store, self.indexer, "weight budget")
        out_hybrid = do_search(self.store, self.indexer, "weight budget", mode="hybrid")
        self.assertEqual(out_default, out_hybrid)

    def test_unknown_mode_normalized_to_hybrid(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", mode="bogus")
        self.assertIn("BM25 lexical", out)  # no embedder -> lexical branch either way

    def test_glob_filters_results(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", glob="docs/*.md")
        self.assertIn("docs/guide.md", out)
        self.assertNotIn("src/model_loader.py", out)

    def test_glob_no_match(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", glob="*.rs")
        self.assertIn("0 result(s)", out)

    def test_glob_note_reports_filtered_count(self) -> None:
        # "budget" matches both docs/guide.md and src/model_loader.py, so the
        # glob actually drops a result and the note must appear.
        out = do_search(self.store, self.indexer, "budget", glob="docs/*.md")
        self.assertIn('glob "docs/*.md" filtered', out)
        self.assertIn("docs/guide.md", out)
        self.assertNotIn("src/model_loader.py", out)

    def test_max_chars_truncates_snippet(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", max_chars=30)
        self.assertIn("docs/guide.md", out)
        # Every snippet line after the header must respect the small limit.
        for line in out.splitlines():
            if line.startswith("   ") and not line.startswith("   1."):
                self.assertLessEqual(len(line) - 3, 40)

    def test_min_score_without_rerank_is_ignored_with_note(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", min_score=0.9)
        self.assertIn("min_score ignored: rerank not applied", out)
        self.assertIn("docs/guide.md", out)

    def test_min_score_none_is_noop(self) -> None:
        out = do_search(self.store, self.indexer, "weight budget", min_score=None)
        self.assertNotIn("min_score", out)

    def test_params_combine(self) -> None:
        out = do_search(
            self.store,
            self.indexer,
            "weight budget",
            mode="lexical",
            glob="docs/*",
            max_chars=200,
            min_score=0.5,
        )
        self.assertIn("docs/guide.md", out)
        self.assertIn("min_score ignored", out)


if __name__ == "__main__":
    unittest.main()