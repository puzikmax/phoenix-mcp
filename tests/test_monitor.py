"""Monitor core (non-GUI) tests: collection helpers, history, alerts, shared cleanup."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from _helpers import ROOT

_TOOLS = ROOT / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import monitor_core as mc  # noqa: E402


def _snap(**over):
    base = {
        "ts": 1000.0,
        "state": "online",
        "state_error": None,
        "index": {
            "present": True,
            "workspace": "C:/ws",
            "files": 3,
            "chunks": 10,
            "vectors": 10,
            "empty": False,
        },
        "workspaces": [
            {
                "key": "k1",
                "name": "ws",
                "workspace": "C:/ws",
                "present": True,
                "files": 3,
                "chunks": 10,
                "vectors": 10,
                "empty": False,
                "npuignore": {"present": False, "stale": False},
            }
        ],
        "cleanup": {"count": 0, "bytes": 0, "indexes": []},
        "log": {
            "stats": {
                "search": {"requests": 1, "errors": 0, "last_ms": 12.0, "p50_ms": 12.0},
                "embed": {"requests": 1, "errors": 0},
            }
        },
        "checks": {"issues": [], "doctor": None},
        "mcp_mem_mb": 10.0,
        "total_mem_mb": 20.0,
    }
    base.update(over)
    return base


class HelperTests(unittest.TestCase):
    def test_npuignore_info_rules_and_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td)
            self.assertFalse(mc.npuignore_info(ws)["present"])
            p = ws / ".npuignore"
            p.write_text("# comment\n\n*.log\n!keep.log\nbuild/\n", encoding="utf-8")
            info = mc.npuignore_info(ws)
            self.assertTrue(info["present"])
            self.assertEqual(info["rules"], 3)
            self.assertIsNotNone(info["mtime"])
            self.assertEqual(info["path"], str(p))

    def test_sparkline_and_percentile(self) -> None:
        self.assertEqual(mc.sparkline([]), "—")
        self.assertEqual(len(mc.sparkline([1, 2, 3, 4], 12)), 4)
        self.assertEqual(mc.percentile([10, 20, 30, 40], 50), 20)

    def test_build_workspaces_orphan_empty_stale(self) -> None:
        collector = mc.Collector.__new__(mc.Collector)
        collector._selected_key = "k1"
        collector._primary_key = "primary"
        exp = mc.expected_models()
        ign_stale = {"present": True, "stale": True, "mtime": 2.0, "rules": 1}
        ign_ok = {"present": True, "stale": False, "mtime": 1.0, "rules": 1}
        infos = {
            "k1": {
                "present": True,
                "workspace": "C:/ws/a",
                "files": 0,
                "chunks": 0,
                "vectors": None,
                "embed_model": exp["embed_name"],
                "embed_dim": exp["embed_dim"],
                "npuignore": ign_stale,
                "dir_bytes": 100,
            },
            "k2": {
                "present": True,
                "workspace": "C:/gone/b",
                "files": 2,
                "chunks": 4,
                "vectors": 4,
                "embed_model": exp["embed_name"],
                "embed_dim": exp["embed_dim"],
                "npuignore": ign_ok,
                "dir_bytes": 300,
            },
            "k3": {"present": False, "workspace": "C:/notindexed/c"},
        }
        items = collector._build_workspaces(infos, exp, orphan_keys={"k2"})
        by_key = {it["key"]: it for it in items}
        self.assertTrue(by_key["k1"]["empty"])
        self.assertTrue(by_key["k1"]["warn"])
        self.assertFalse(by_key["k1"]["orphan"])
        self.assertTrue(by_key["k2"]["orphan"])
        self.assertTrue(by_key["k2"]["warn"])
        self.assertEqual(by_key["k2"]["index_bytes"], 300)
        self.assertFalse(by_key["k3"]["orphan"])
        self.assertFalse(by_key["k3"]["present"])

    def test_orphan_rows_synthetic(self) -> None:
        rows = mc.Collector._orphan_rows(
            [
                {"key": "o1", "workspace": "C:/gone/o1", "path": "C:/idx/o1", "bytes": 512},
                {"key": "existing", "workspace": "C:/ws", "path": "C:/idx/e", "bytes": 1},
            ],
            {"existing"},
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["key"], "o1")
        self.assertEqual(row["name"], "o1")
        self.assertTrue(row["orphan"])
        self.assertTrue(row["warn"])
        self.assertEqual(row["index_bytes"], 512)


class EngineLogTests(unittest.TestCase):
    def test_requests_errors_and_events(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "engine.log"
            log.write_text(
                "[req] POST /search count=8 -> 200 (total 12.5 ms, npu 7.0 ms)\n"
                "[req] POST /embed count=1 -> 500 (total 5.0 ms)\n"
                '[npu-encoder] listening on 127.0.0.1:17653\n',
                encoding="utf-8",
            )
            mon = mc.EngineLogMonitor(log)
            self.assertTrue(mon.poll())
            snap = mon.snapshot()
            self.assertEqual(snap["stats"]["search"]["requests"], 1)
            self.assertEqual(snap["stats"]["search"]["errors"], 0)
            self.assertEqual(snap["stats"]["search"]["last_ms"], 12.5)
            self.assertEqual(snap["stats"]["search"]["last_npu_ms"], 7.0)
            self.assertEqual(snap["stats"]["embed"]["requests"], 1)
            self.assertEqual(snap["stats"]["embed"]["errors"], 1)
            self.assertIn("слушает", snap["last_event"]["text"])
            # Offset tracking: no new bytes -> no poll.
            self.assertFalse(mon.poll())


class IndexMonitorTests(unittest.TestCase):
    def test_empty_rebuild_hint_and_npuignore_stale(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ws = base / "ws"
            ws.mkdir()
            home = base / "home"
            idx_dir = home / "indexes" / "key"
            idx_dir.mkdir(parents=True)
            db = idx_dir / "index.sqlite"
            con = sqlite3.connect(db)
            con.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            con.execute("CREATE TABLE files (path TEXT PRIMARY KEY, mtime_ns INTEGER, size INTEGER, lang TEXT, n_chunks INTEGER, indexed_at REAL)")
            con.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, start_line INTEGER, end_line INTEGER, symbol TEXT, lang TEXT, content TEXT)")
            con.execute("CREATE TABLE rerank_cache (key TEXT PRIMARY KEY, score REAL, logit_diff REAL, created_at REAL, last_used_at REAL)")
            con.execute("INSERT INTO meta VALUES ('workspace', ?)", (str(ws),))
            scan_ts = time.time()
            con.execute("INSERT INTO meta VALUES ('last_scan_finished_at', ?)", (str(scan_ts),))
            con.commit()
            con.close()
            ign = ws / ".npuignore"
            ign.write_text("*.log\n", encoding="utf-8")
            old = scan_ts - 1000
            os.utime(ign, (old, old))
            mon = mc.IndexMonitor(ws, home, refresh_seconds=0.0, index_dir=idx_dir)
            info = mon.get()
            self.assertTrue(info["present"])
            self.assertTrue(info["empty"])
            self.assertTrue(info["rebuild_hint"])
            self.assertFalse(info["npuignore"]["stale"])
            # Touch .npuignore after the recorded scan finish.
            newer = scan_ts + 5
            os.utime(ign, (newer, newer))
            mon2 = mc.IndexMonitor(ws, home, refresh_seconds=0.0, index_dir=idx_dir)
            info2 = mon2.get()
            self.assertTrue(info2["npuignore"]["stale"])
            self.assertFalse(info2["sidecar_exists"])


class CollectorCleanupTests(unittest.TestCase):
    def test_collect_uses_shared_scan_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base / "home"
            ws = base / "ws"
            ws.mkdir()
            orphan = home / "indexes" / "nodbkey"
            orphan.mkdir(parents=True)
            (orphan / "vectors.bin").write_bytes(b"0" * 64)
            env = {
                "NPU_RAG_HOME": str(home),
                "NPU_RAG_EMBED": "0",
                "NPU_RAG_RERANK": "0",
            }
            with mock.patch.dict(os.environ, env):
                collector = mc.Collector(ws, projects_root=None)
                collector.health.check = lambda: {
                    "online": False, "timeout": False, "error": "down", "data": None
                }
                collector.proc_sampler.sample = lambda *_a, **_k: ([], None)
                collector._doctor_checks = lambda *_a, **_k: []  # type: ignore[assignment]
                snap = collector.collect(force_health=True)
            self.assertEqual(snap["cleanup"]["count"], 1)
            self.assertGreaterEqual(snap["cleanup"]["bytes"], 64)
            keys = {it["key"] for it in snap["workspaces"]}
            self.assertIn("nodbkey", keys)
            row = next(it for it in snap["workspaces"] if it["key"] == "nodbkey")
            self.assertTrue(row["orphan"])

    def test_collect_reads_usage_stats_for_selected_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            home = base / "home"
            ws = base / "ws"
            ws.mkdir()
            key = mc.workspace_key(ws)
            usage_file = home / "mcp_usage.jsonl"
            usage_file.parent.mkdir(parents=True)
            usage_file.write_text(
                json.dumps(
                    {"ts": 1.0, "ws": key, "tool": "rag_search",
                     "out": 400, "base": 4000, "files": [["fa", 4000]]}
                )
                + "\n"
                + json.dumps(
                    {"ts": 2.0, "ws": "other", "tool": "rag_search",
                     "out": 10, "base": 100, "files": [["fb", 100]]}
                )
                + "\n",
                encoding="utf-8",
            )
            env = {
                "NPU_RAG_HOME": str(home),
                "NPU_RAG_EMBED": "0",
                "NPU_RAG_RERANK": "0",
            }
            with mock.patch.dict(os.environ, env):
                collector = mc.Collector(ws, projects_root=None)
                collector.health.check = lambda: {
                    "online": False, "timeout": False, "error": "down", "data": None
                }
                collector.proc_sampler.sample = lambda *_a, **_k: ([], None)
                collector._doctor_checks = lambda *_a, **_k: []  # type: ignore[assignment]
                snap = collector.collect(force_health=True)
            us = snap["usage"]
            self.assertEqual(us["calls"], 1)
            self.assertEqual(us["searches"], 1)
            self.assertEqual(us["mcp_tokens"], 100)
            self.assertEqual(us["baseline_tokens"], 1000)
            self.assertEqual(us["saved_tokens"], 900)


class HistoryTests(unittest.TestCase):
    def test_sample_fields(self) -> None:
        sample = mc.sample_from_snapshot(_snap())
        self.assertTrue(sample["online"])
        self.assertEqual(sample["chunks"], 10)
        self.assertEqual(sample["coverage"], 100.0)
        self.assertEqual(sample["requests"], 2)
        self.assertEqual(sample["errors"], 0)

    def test_history_record_throttle_rotation_and_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "hist.jsonl"
            store = mc.HistoryStore(path=path, max_lines=5, min_interval=5.0)
            self.assertTrue(store.record(_snap(ts=100.0), now=100.0))
            self.assertFalse(store.record(_snap(ts=101.0), now=101.0))
            for i in range(2, 8):
                self.assertTrue(store.record(_snap(ts=100.0 + i * 5), now=100.0 + i * 5, force=True))
            rows = store.read(now=200.0)
            self.assertEqual(len(rows), 5)
            self.assertAlmostEqual(rows[0]["ts"], 115.0)
            self.assertAlmostEqual(rows[-1]["ts"], 135.0)
            recent = store.read(since_seconds=10.0, now=135.0)
            self.assertEqual(len(recent), 3)
            self.assertAlmostEqual(recent[0]["ts"], 125.0)
            # Malformed lines are ignored.
            with path.open("a", encoding="utf-8") as fh:
                fh.write("not json\n")
            self.assertEqual(len(mc.read_history(path=path, now=200.0)), 5)


class AlertTests(unittest.TestCase):
    def test_engine_down_recovery_dedup(self) -> None:
        eng = mc.AlertEngine(offline_seconds=15.0)
        self.assertEqual(eng.update(_snap(ts=100.0)), [])
        self.assertEqual(eng.update(_snap(ts=101.0, state="offline")), [])
        alerts = eng.update(_snap(ts=120.0, state="offline"))
        self.assertEqual([a.key for a in alerts], ["engine_down"])
        self.assertEqual(eng.update(_snap(ts=125.0, state="offline")), [])
        alerts = eng.update(_snap(ts=130.0, state="online"))
        self.assertEqual([a.key for a in alerts], ["engine_up"])

    def test_empty_index_and_stalled_coverage(self) -> None:
        eng = mc.AlertEngine(empty_seconds=60.0, coverage_stall_seconds=120.0)
        ws = [{
            "key": "k1", "name": "ws", "workspace": "C:/ws", "present": True,
            "files": 0, "chunks": 0, "vectors": None, "empty": True,
            "npuignore": {"present": False, "stale": False},
        }]
        snap = _snap(workspaces=ws, index={**_snap()["index"], "empty": True, "files": 0, "chunks": 0, "vectors": None})
        self.assertEqual(eng.update(snap, now=200.0), [])
        self.assertEqual(eng.update(snap, now=230.0), [])
        alerts = eng.update(snap, now=261.0)
        self.assertIn("index_empty", [a.key for a in alerts])
        self.assertEqual(eng.update(snap, now=270.0), [])

        eng2 = mc.AlertEngine(coverage_stall_seconds=120.0)
        ws_part = [{
            "key": "k1", "name": "ws", "workspace": "C:/ws", "present": True,
            "files": 2, "chunks": 10, "vectors": 5, "empty": False,
            "npuignore": {"present": False, "stale": False},
        }]
        snap2 = _snap(workspaces=ws_part, index={**_snap()["index"], "chunks": 10, "vectors": 5})
        self.assertEqual(eng2.update(snap2, now=300.0), [])
        self.assertEqual(eng2.update(snap2, now=400.0), [])
        alerts = eng2.update(snap2, now=421.0)
        self.assertIn("coverage_stalled", [a.key for a in alerts])
        self.assertNotIn("coverage_stalled", [a.key for a in eng2.update(snap2, now=430.0)])
        # Progress resets the stall state.
        ws_done = [dict(ws_part[0], vectors=10)]
        snap3 = _snap(workspaces=ws_done, index={**_snap()["index"], "chunks": 10, "vectors": 10})
        self.assertEqual(eng2.update(snap3, now=440.0), [])
        self.assertNotIn("coverage_stalled", [a.key for a in eng2.update(snap2, now=600.0)])

    def test_stale_npuignore_once_per_mtime_and_orphans(self) -> None:
        eng = mc.AlertEngine()
        ws = [{
            "key": "k1", "name": "ws", "workspace": "C:/ws", "present": True,
            "files": 1, "chunks": 1, "vectors": 1, "empty": False,
            "npuignore": {"present": True, "stale": True, "mtime": 10.0},
        }]
        snap = _snap(workspaces=ws, cleanup={"count": 2, "bytes": 5 * 1024 * 1024, "indexes": []})
        keys = [a.key for a in eng.update(snap, now=10.0)]
        self.assertIn("npuignore_stale:k1", keys)
        self.assertIn("orphans", keys)
        self.assertEqual(eng.update(snap, now=11.0), [])
        ws[0]["npuignore"] = {"present": True, "stale": True, "mtime": 20.0}
        keys = [a.key for a in eng.update(snap, now=12.0)]
        self.assertIn("npuignore_stale:k1", keys)

    def test_new_errors_cooldown_and_doctor_fail(self) -> None:
        eng = mc.AlertEngine(error_cooldown=60.0, doctor_cooldown=1800.0)
        snap0 = _snap()
        self.assertEqual(eng.update(snap0, now=100.0), [])
        snap1 = _snap(log={"stats": {"search": {"requests": 2, "errors": 1}}})
        keys = [a.key for a in eng.update(snap1, now=110.0)]
        self.assertIn("log_errors", keys)
        snap2 = _snap(log={"stats": {"search": {"requests": 3, "errors": 2}}})
        self.assertNotIn("log_errors", [a.key for a in eng.update(snap2, now=120.0)])
        snap3 = _snap(log={"stats": {"search": {"requests": 4, "errors": 3}}})
        self.assertIn("log_errors", [a.key for a in eng.update(snap3, now=180.0)])

        doc = {"verdict": "FAIL", "ok": 0, "warn": 0, "fail": 1,
               "checks": [{"status": "FAIL", "name": "disk", "detail": "0.5 GB", "hint": "free space"}]}
        dsnap = _snap(checks={"issues": [], "doctor": doc})
        self.assertIn("doctor_fail:disk", [a.key for a in eng.update(dsnap, now=200.0)])
        self.assertNotIn("doctor_fail:disk", [a.key for a in eng.update(dsnap, now=250.0)])
        self.assertIn("doctor_fail:disk", [a.key for a in eng.update(dsnap, now=2100.0)])


if __name__ == "__main__":
    unittest.main()
