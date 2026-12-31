"""Stage 3.4: .npuignore — exclusion rules for indexing and live-reindex."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from _helpers import write, wait_idle

from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.ignore import IgnoreRules
from npu_rag_mcp.store import Store


class IgnoreRulesTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.rules = IgnoreRules(self.root)
        self._mtime_seq = 0

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write(self, text: str) -> None:
        p = self.root / ".npuignore"
        write(p, text)
        # Force a strictly increasing absolute mtime so refresh() reloads even
        # for fast consecutive writes within the same filesystem tick.
        self._mtime_seq += 1
        base = 1_700_000_000_000_000_000  # fixed epoch (ns)
        os.utime(p, ns=(base, base + self._mtime_seq * 10_000_000))
        self.rules.refresh()

    def test_no_file_no_rules(self) -> None:
        self.rules.refresh()
        self.assertEqual(self.rules.rule_count, 0)
        self.assertFalse(self.rules.ignored("src/anything.py"))

    def test_simple_name_matches_any_depth(self) -> None:
        self._write("*.log\n")
        self.assertTrue(self.rules.ignored("build/app.log"))
        self.assertTrue(self.rules.ignored("app.log"))
        self.assertFalse(self.rules.ignored("src/app.py"))

    def test_comment_and_blank_lines_ignored(self) -> None:
        self._write("# comment\n\n   \n*.tmp\n")
        self.assertEqual(self.rules.rule_count, 1)
        self.assertTrue(self.rules.ignored("a.tmp"))

    def test_dir_rule_with_trailing_slash(self) -> None:
        self._write("node_modules/\n")
        self.assertTrue(self.rules.ignored("node_modules/pkg/index.js"))
        self.assertTrue(self.rules.ignored("deep/node_modules/x"))
        self.assertFalse(self.rules.ignored("src/main.py"))

    def test_anchored_root_rule(self) -> None:
        self._write("/draft.md\n")
        self.assertTrue(self.rules.ignored("draft.md"))
        self.assertFalse(self.rules.ignored("docs/draft.md"))

    def test_double_star_across_segments(self) -> None:
        self._write("vendor/**\n")
        self.assertTrue(self.rules.ignored("vendor/a/b/c.txt"))
        self.assertFalse(self.rules.ignored("src/vendor/a.txt"))

    def test_negation_last_match_wins(self) -> None:
        self._write("*.log\n!keep.log\n")
        self.assertTrue(self.rules.ignored("app.log"))
        self.assertFalse(self.rules.ignored("keep.log"))

    def test_negation_reincludes_under_excluded_dir(self) -> None:
        # Documented simplification vs git: ! can re-include even when the
        # parent directory was excluded by an earlier rule.
        self._write("build/\n!build/important.txt\n")
        self.assertTrue(self.rules.ignored("build/other.txt"))
        self.assertFalse(self.rules.ignored("build/important.txt"))

    def test_question_mark_single_segment(self) -> None:
        self._write("data-?.csv\n")
        self.assertTrue(self.rules.ignored("data-1.csv"))
        self.assertFalse(self.rules.ignored("data-12.csv"))

    def test_windows_separators_normalized(self) -> None:
        self._write("*.log\n")
        self.assertTrue(self.rules.ignored("build\\app.log"))

    def test_reload_on_change(self) -> None:
        self._write("*.log\n")
        self.assertTrue(self.rules.ignored("a.log"))
        self._write("*.tmp\n")
        self.assertFalse(self.rules.ignored("a.log"))
        self.assertTrue(self.rules.ignored("a.tmp"))

    def test_reload_on_delete(self) -> None:
        self._write("*.log\n")
        self.assertTrue(self.rules.ignored("a.log"))
        (self.root / ".npuignore").unlink()
        self.rules.refresh()
        self.assertFalse(self.rules.ignored("a.log"))


class NpuIgnoreIndexerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        write(self.root / "src" / "keep.py", "def keep():\n    return 1\n")
        write(self.root / "build" / "generated.py", "def generated():\n    return 2\n")
        write(self.root / "notes.log", "log line weight budget\n")
        self.db = Path(self._tmp.name) / "idx" / "index.sqlite"
        self.store = Store(self.db)
        self.indexer = Indexer(self.store, self.root)

    def tearDown(self) -> None:
        self.indexer.stop()
        self.store.close()
        self._tmp.cleanup()

    def test_ignored_files_not_indexed(self) -> None:
        write(self.root / ".npuignore", "build/\n*.log\n")
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))
        wait_idle(self.indexer)
        paths = {r[0] for r in self.store._conn.execute("SELECT path FROM files")}
        self.assertIn("src/keep.py", paths)
        self.assertNotIn("build/generated.py", paths)
        self.assertNotIn("notes.log", paths)

    def test_ignored_file_removed_from_index_on_reindex(self) -> None:
        # Index everything first (no .npuignore), then add one and re-scan:
        # the now-ignored file must be deleted from the index.
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))
        wait_idle(self.indexer)
        paths = {r[0] for r in self.store._conn.execute("SELECT path FROM files")}
        self.assertIn("notes.log", paths)
        write(self.root / ".npuignore", "*.log\n")
        self.indexer.trigger(force=True)
        wait_idle(self.indexer)
        paths = {r[0] for r in self.store._conn.execute("SELECT path FROM files")}
        self.assertNotIn("notes.log", paths)
        self.assertIn("src/keep.py", paths)


if __name__ == "__main__":
    unittest.main()