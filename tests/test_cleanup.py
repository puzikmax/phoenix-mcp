"""Stage 3.6: rag_cleanup — orphaned index removal (dry-run default, confirm to delete)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _helpers import write

from npu_rag_mcp import config
from npu_rag_mcp.mcp import RAGServer
from npu_rag_mcp.store import Store


class _CleanupHarness:
    """tool_cleanup only needs `root`."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()


def _make_index(home: Path, key: str, workspace: str | None) -> Path:
    """Create indexes/<key>/index.sqlite (a real DB) with an optional workspace meta.

    `workspace=None` leaves the meta unset, which is the "no readable workspace"
    case tool_cleanup must treat as an orphan (unless the dir is the current one).
    """
    d = home / "indexes" / key
    d.mkdir(parents=True, exist_ok=True)
    db = d / "index.sqlite"
    s = Store(db)
    try:
        if workspace is not None:
            s.meta_set("workspace", workspace)
    finally:
        s.close()
    (d / "vectors.bin").write_bytes(b"0" * 64)
    return d


class CleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.home = self.base / "home"
        self.ws = self.base / "ws"
        self.ws.mkdir()
        self._env = mock.patch.dict(
            os.environ,
            {"NPU_RAG_HOME": str(self.home), "NPU_RAG_EMBED": "0", "NPU_RAG_RERANK": "0"},
        )
        self._env.start()
        self.h = _CleanupHarness(self.ws)
        self.cleanup = RAGServer.tool_cleanup

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def test_no_index_dir_nothing_to_do(self) -> None:
        out = self.cleanup(self.h, {})
        self.assertIn("no index directory", out)

    def test_dry_run_lists_orphans_deletes_nothing(self) -> None:
        live = self.base / "live_ws"
        live.mkdir()
        healthy = _make_index(self.home, "healthykey", str(live))
        orphan = _make_index(self.home, "orphankey", str(self.base / "gone_ws"))
        before_healthy = sorted(p.name for p in healthy.iterdir())
        out = self.cleanup(self.h, {})  # dry run
        self.assertIn("dry run", out)
        self.assertIn("orphankey", out)
        self.assertIn("1 orphaned", out)
        # Nothing deleted.
        self.assertTrue(healthy.is_dir())
        self.assertTrue(orphan.is_dir())
        self.assertEqual(sorted(p.name for p in healthy.iterdir()), before_healthy)

    def test_confirm_deletes_only_orphans(self) -> None:
        live = self.base / "live_ws"
        live.mkdir()
        healthy = _make_index(self.home, "healthykey", str(live))
        orphan = _make_index(self.home, "orphankey", str(self.base / "gone_ws"))
        out = self.cleanup(self.h, {"confirm": True})
        self.assertIn("removed 1/1", out)
        self.assertFalse(orphan.is_dir())
        self.assertTrue(healthy.is_dir())

    def test_current_workspace_never_deleted_even_without_meta(self) -> None:
        # An index dir whose name matches the current workspace key but has no
        # readable workspace meta must be kept (never delete the live index).
        current_key = config.workspace_key(self.ws)
        cur = _make_index(self.home, current_key, None)
        out = self.cleanup(self.h, {"confirm": True})
        self.assertIn("no orphaned", out)
        self.assertTrue(cur.is_dir())

    def test_no_meta_treated_as_orphan_when_not_current(self) -> None:
        # A real DB with no workspace meta: tool_cleanup cannot prove it is
        # live, so (when it is not the current workspace) it is an orphan.
        orphan = _make_index(self.home, "weirdkey", None)
        out = self.cleanup(self.h, {})
        self.assertIn("weirdkey", out)
        self.assertIn("workspace meta unreadable", out)
        out2 = self.cleanup(self.h, {"confirm": True})
        self.assertIn("removed 1/1", out2)
        self.assertFalse(orphan.is_dir())

    def test_multiple_orphans_all_listed(self) -> None:
        _make_index(self.home, "orph1", str(self.base / "gone1"))
        _make_index(self.home, "orph2", str(self.base / "gone2"))
        out = self.cleanup(self.h, {})
        self.assertIn("2 orphaned", out)
        self.assertIn("orph1", out)
        self.assertIn("orph2", out)


if __name__ == "__main__":
    unittest.main()