"""Stage 3.6: rag_cleanup — orphaned index removal (dry-run default, confirm to delete)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _helpers import write

from npu_rag_mcp import cleanup, config, usage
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

    def test_scan_orphans_shared_helper(self) -> None:
        live = self.base / "live_ws"
        live.mkdir()
        healthy = _make_index(self.home, "healthykey", str(live))
        missing = _make_index(self.home, "missingkey", str(self.base / "gone_ws"))
        no_meta = _make_index(self.home, "nometa", None)
        no_db = self.home / "indexes" / "emptydir"
        no_db.mkdir(parents=True)
        (no_db / "vectors.bin").write_bytes(b"x" * 128)
        current_key = config.workspace_key(self.ws)
        primary = _make_index(self.home, current_key, None)

        scan = cleanup.scan_orphans(self.home / "indexes", current_key)
        by_key = {o["key"]: o for o in scan["orphans"]}
        self.assertEqual(scan["kept"], 2)
        self.assertEqual(scan["count"], 3)
        self.assertNotIn("healthykey", by_key)
        self.assertNotIn(current_key, by_key)
        self.assertEqual(by_key["missingkey"]["workspace"], str(self.base / "gone_ws"))
        self.assertTrue(by_key["missingkey"]["meta_readable"])
        self.assertFalse(by_key["nometa"]["meta_readable"])
        self.assertFalse(by_key["emptydir"]["meta_readable"])
        self.assertEqual(by_key["emptydir"]["bytes"], 128)
        self.assertGreater(by_key["missingkey"]["bytes"], 0)
        self.assertEqual(scan["bytes"], sum(o["bytes"] for o in scan["orphans"]))
        # Everything still exists: scan is read-only.
        for path in (healthy, missing, no_meta, no_db, primary):
            self.assertTrue(path.is_dir())


class _StatusHarness:
    """Minimal attributes needed by RAGServer.tool_status."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.index_path = self.root / "index.sqlite"

        class _Store:
            def stats(self):
                return {"files": 0, "chunks": 0, "bytes": 0}

        class _Indexer:
            def snapshot(self):
                return {
                    "phase": "idle",
                    "pending": False,
                    "initial_ready": True,
                    "busy": False,
                    "total": 0,
                    "done": 0,
                    "current": "",
                    "finished_at": 0,
                    "last_error": None,
                }

        class _Embedder:
            def activate(self):
                pass

            def status(self):
                return {
                    "enabled": False,
                    "phase": "disabled",
                    "last_error": None,
                    "embedded": 0,
                    "total": 0,
                    "sidecar_exists": False,
                    "sidecar_path": "",
                    "sidecar_size": 0,
                    "engine_health": None,
                    "rerank": {"enabled": False},
                }

        self.store = _Store()
        self.indexer = _Indexer()
        self.embedder = _Embedder()


class StatusOrphanTests(unittest.TestCase):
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
        self.h = _StatusHarness(self.ws)

    def tearDown(self) -> None:
        self._env.stop()
        self._tmp.cleanup()

    def test_status_reports_orphan_indexes(self) -> None:
        text = RAGServer.tool_status(self.h)
        self.assertNotIn("orphan_indexes", text)
        _make_index(self.home, "orphankey", str(self.base / "gone_ws"))
        text = RAGServer.tool_status(self.h)
        self.assertIn("orphan_indexes: 1", text)
        self.assertIn("rag_cleanup", text)

    def test_status_reports_token_savings(self) -> None:
        self.assertNotIn("token_savings", RAGServer.tool_status(self.h))
        usage.record_usage(
            config.workspace_key(self.ws),
            "rag_search",
            400,
            4000,
            files=[("fa", 4000)],
            ts=1.0,
        )
        text = RAGServer.tool_status(self.h)
        self.assertIn("token_savings: ~900 tokens", text)
        self.assertIn("searches=1", text)

    def test_stats_tool_reports_savings(self) -> None:
        text = RAGServer.tool_stats(self.h, {})
        self.assertIn("rag_stats:", text)
        self.assertIn("no tool calls recorded", text)
        usage.record_usage(
            config.workspace_key(self.ws), "rag_search", 400, 4000,
            files=[("fa", 4000)], ts=1.0,
        )
        usage.record_usage(
            "otherkey", "rag_search", 100, 10000,
            files=[("fb", 10000)], ts=2.0,
        )
        text = RAGServer.tool_stats(self.h, {})
        self.assertIn("calls: 1 · searches: 1", text)
        self.assertIn("saved: ~900 tokens (90.0%)", text)
        self.assertIn(f"scope: workspace {self.ws.resolve()}", text)
        text_all = RAGServer.tool_stats(self.h, {"all_workspaces": True})
        self.assertIn("scope: all workspaces", text_all)
        self.assertIn("calls: 2 · searches: 2", text_all)


if __name__ == "__main__":
    unittest.main()