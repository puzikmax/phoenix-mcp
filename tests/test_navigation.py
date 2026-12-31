"""Stage 3.7: navigation tools — rag_outline, rag_related, rag_diff."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from _helpers import wait_idle, write

from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.mcp import RAGServer
from npu_rag_mcp.store import Store


class _NavHarness(RAGServer):
    """RAGServer without threads/DB init: just root, store and optional embedder."""

    def __init__(self, root: Path, store: Store, embedder=None) -> None:
        self.root = root.resolve()
        self.store = store
        self.embedder = embedder


class NavigationFixture(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.root = self.base / "ws"
        self.root.mkdir()
        write(
            self.root / "src" / "model_loader.py",
            "class ModelLoader:\n"
            "    def load_model(self, path):\n"
            "        return path\n"
            "\n"
            "def compute_budget(total, used):\n"
            "    return total - used\n",
        )
        write(
            self.root / "docs" / "guide.md",
            "# Guide\n"
            "\n"
            "Intro text.\n"
            "\n"
            "## Usage\n"
            "\n"
            "More text.\n",
        )
        write(
            self.root / "src" / "other.py",
            "def unrelated_helper():\n"
            "    # needle_token lives here too\n"
            "    return 42\n",
        )
        long_lines: list[str] = []
        for i in range(1, 13):
            long_lines.extend(
                [
                    f"def step_{i}(value):",
                    f"    # needle_token block_{i}",
                    f"    value += {i}",
                    f"    value += {i + 1}",
                    f"    value += {i + 2}",
                    f"    value += {i + 3}",
                    f"    value += {i + 4}",
                    f"    value += {i + 5}",
                    f"    value += {i + 6}",
                    f"    return value",
                    "",
                ]
            )
        write(self.root / "src" / "long_module.py", "\n".join(long_lines) + "\n")
        self.db = self.base / "idx" / "index.sqlite"
        self.store = Store(self.db)
        self.indexer = Indexer(self.store, self.root)
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))
        wait_idle(self.indexer)
        self.h = _NavHarness(self.root, self.store)
        self.outline = RAGServer.tool_outline
        self.related = RAGServer.tool_related
        self.diff = RAGServer.tool_diff

    def tearDown(self) -> None:
        self.indexer.stop()
        self.store.close()
        self._tmp.cleanup()


class OutlineTests(NavigationFixture):
    def test_file_outline_has_symbols_and_ranges(self) -> None:
        out = self.outline(self.h, {"path": "src/model_loader.py"})
        self.assertIn("rag_outline: 1 file(s) · 3 symbol(s)", out)
        self.assertIn("L1-4  ModelLoader", out)
        self.assertIn("L2-4  ModelLoader.load_model", out)
        self.assertIn("L5-6  compute_budget", out)
        self.assertIn("class ModelLoader:", out)

    def test_markdown_outline_chain(self) -> None:
        out = self.outline(self.h, {"path": "docs/guide.md"})
        self.assertIn("rag_outline: 1 file(s) · 2 symbol(s)", out)
        self.assertIn("L1-7  Guide", out)
        self.assertIn("L5-7  Guide > Usage", out)

    def test_directory_and_glob(self) -> None:
        out = self.outline(self.h, {"path": "src"})
        self.assertIn("rag_outline: 3 file(s)", out)
        self.assertIn("src/model_loader.py", out)
        self.assertIn("src/long_module.py", out)
        self.assertNotIn("docs/guide.md", out)
        out2 = self.outline(self.h, {"glob": "docs/*.md"})
        self.assertIn("rag_outline: 1 file(s)", out2)
        self.assertIn("docs/guide.md", out2)
        self.assertNotIn("model_loader.py", out2)

    def test_max_files_and_max_symbols_notes(self) -> None:
        out = self.outline(self.h, {"path": "src", "max_files": 1, "max_symbols": 1})
        self.assertIn("rag_outline: 1 file(s)", out)
        self.assertIn("showing first 1 of 3 file(s)", out)
        self.assertIn("1 of 12 symbol(s)", out)
        self.assertNotIn("step_2", out)

    def test_empty_and_binary_files(self) -> None:
        write(self.root / "src" / "empty.txt", "")
        (self.root / "src" / "blob.bin").write_bytes(b"\x00\x01\x02")
        out = self.outline(self.h, {"path": "src/empty.txt"})
        self.assertIn("(no symbols detected)", out)
        out2 = self.outline(self.h, {"path": "src/blob.bin"})
        self.assertIn("skipped: binary", out2)

    def test_path_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.outline(self.h, {"path": "../outside.py"})
        with self.assertRaises(ValueError):
            self.outline(self.h, {"path": "src/missing.py"})
        with self.assertRaises(ValueError):
            self.outline(self.h, {"max_files": 0})


class RelatedTests(NavigationFixture):
    def test_neighbors_and_similar_chunks(self) -> None:
        chunks = self.store.chunks_for_path("src/long_module.py")
        self.assertGreaterEqual(len(chunks), 2)
        seed = chunks[1]
        out = self.related(
            self.h,
            {
                "path": "src/long_module.py",
                "line": seed["end_line"],
                "neighbors": 1,
                "k": 3,
            },
        )
        self.assertIn(
            f"rag_related src/long_module.py:{seed['start_line']}-{seed['end_line']}",
            out,
        )
        self.assertIn("chunk 2/", out)
        self.assertIn("neighbors (1):", out)
        self.assertIn(
            f"src/long_module.py:{chunks[0]['start_line']}-{chunks[0]['end_line']}",
            out,
        )
        self.assertIn("similar (", out)
        self.assertIn("src/other.py", out)

    def test_neighbors_zero_and_line_fallback(self) -> None:
        chunks = self.store.chunks_for_path("src/long_module.py")
        out = self.related(
            self.h,
            {
                "path": "src/long_module.py",
                "line": 10_000,
                "neighbors": 0,
                "k": 1,
                "mode": "lexical",
            },
        )
        self.assertIn(f"chunk {len(chunks)}/{len(chunks)}", out)
        self.assertNotIn("neighbors (", out)
        self.assertIn("(BM25)", out)

    def test_semantic_without_vectors_falls_back_to_bm25(self) -> None:
        out = self.related(
            self.h,
            {"path": "src/other.py", "line": 1, "mode": "semantic", "k": 2},
        )
        self.assertIn("note: semantic mode: vector search unavailable", out)
        self.assertIn("BM25 fallback", out)
        self.assertIn("similar (", out)

    def test_unindexed_file_message(self) -> None:
        write(self.root / "src" / "fresh.py", "def fresh():\n    return 1\n")
        out = self.related(self.h, {"path": "src/fresh.py"})
        self.assertIn("no indexed chunks", out)

    def test_path_and_arg_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.related(self.h, {"path": "../outside.py"})
        with self.assertRaises(ValueError):
            self.related(self.h, {"path": "src/model_loader.py", "line": 0})
        with self.assertRaises(ValueError):
            self.related(self.h, {"path": "src/model_loader.py", "mode": "bogus"})
        with self.assertRaises(ValueError):
            self.related(self.h, {"path": "src/model_loader.py", "k": 999})


class DiffTests(NavigationFixture):
    def test_index_changes_and_query(self) -> None:
        out0 = self.diff(self.h, {"mode": "index"})
        self.assertIn("rag_diff: 0 path(s) not indexed", out0)
        self.assertIn("(index up to date)", out0)
        write(
            self.root / "src" / "other.py",
            "def unrelated_helper():\n"
            "    # needle_budget changed here\n"
            "    return 45\n"
            "    # extra line\n",
        )
        write(self.root / "src" / "new_file.py", "needle_budget = 7\n")
        (self.root / "docs" / "guide.md").unlink()
        out = self.diff(self.h, {"mode": "index"})
        self.assertIn("rag_diff: 3 path(s) not indexed", out)
        self.assertIn(f"  {'modified':<9} src/other.py", out)
        self.assertIn(f"  {'new':<9} src/new_file.py", out)
        self.assertIn(f"  {'deleted':<9} docs/guide.md", out)
        out_q = self.diff(
            self.h, {"mode": "index", "query": "needle_budget", "k": 5}
        )
        self.assertIn('query "needle_budget" in changed files:', out_q)
        self.assertIn("src/other.py:2:", out_q)
        self.assertIn("src/new_file.py:1: needle_budget = 7", out_q)

    def test_non_git_workspace_message(self) -> None:
        out = self.diff(self.h, {"mode": "git"})
        self.assertIn("rag_diff: git unavailable", out)
        out_all = self.diff(self.h, {"mode": "all"})
        self.assertIn("note: git unavailable", out_all)
        self.assertIn("not indexed (disk vs index):", out_all)

    def test_git_worktree_and_base_diff(self) -> None:
        if not shutil.which("git"):
            self.skipTest("git is not available")
        repo = self.base / "gitws"
        repo.mkdir()
        write(repo / "a.py", "def a():\n    return 1\n")
        write(repo / "b.py", "def b():\n    return 2\n")

        def git(*args: str) -> None:
            subprocess.run(
                ["git", "-C", str(repo), *args],
                check=True,
                capture_output=True,
                text=True,
            )

        git("init")
        git("add", "-A")
        git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "one")
        write(repo / "a.py", "def a():\n    return 10\n# changed\n")
        (repo / "b.py").unlink()
        git("add", "-A")
        git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "two")
        write(repo / "c.py", "def c():\n    return 3\n")

        h = _NavHarness(repo, self.store)
        out_base = self.diff(h, {"mode": "git", "base": "HEAD~1"})
        self.assertIn("rag_diff: 3 changed path(s) · git diff vs HEAD~1", out_base)
        self.assertIn(f"  {'modified':<9} a.py", out_base)
        self.assertIn(f"  {'deleted':<9} b.py", out_base)
        self.assertIn(f"  {'untracked':<9} c.py", out_base)

        write(repo / "a.py", "def a():\n    return 99\n# changed again\n")
        out_wt = self.diff(h, {"mode": "git"})
        self.assertIn("rag_diff: 2 changed path(s) · git working tree", out_wt)
        self.assertIn(f"  {'modified':<9} a.py", out_wt)
        self.assertIn(f"  {'untracked':<9} c.py", out_wt)
        self.assertNotIn("b.py", out_wt)

    def test_diff_arg_validation(self) -> None:
        with self.assertRaises(ValueError):
            self.diff(self.h, {"mode": "bogus"})
        with self.assertRaises(ValueError):
            self.diff(self.h, {"mode": "index", "base": "HEAD"})
        with self.assertRaises(ValueError):
            self.diff(self.h, {"k": 0})


if __name__ == "__main__":
    unittest.main()
