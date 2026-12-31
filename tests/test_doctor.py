"""Stage 3.5: rag_doctor — read-only OK/WARN/FAIL checklist."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from npu_rag_mcp import config, doctor


class _StubStore:
    def __init__(self, stats: dict[str, int]) -> None:
        self._stats = stats

    def stats(self) -> dict[str, int]:
        return self._stats


class _StubEmbedder:
    def __init__(self, status: dict) -> None:
        self._status = status

    def status(self) -> dict:
        return self._status

    def activate(self) -> None:
        pass


class _StubServer:
    def __init__(self, root: Path, index_path: Path, stats: dict, embedder_status: dict) -> None:
        self.root = root
        self.index_path = index_path
        self.store = _StubStore(stats)
        self.embedder = _StubEmbedder(embedder_status)


def _disabled_embedder_status() -> dict:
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
        "rerank": {"enabled": False, "dir_exists": False, "model": "x", "dir": "y"},
    }


class DoctorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.ws = self.base / "ws"
        self.ws.mkdir()
        self.repo = self.base / "repo"
        (self.repo / "models" / "test").mkdir(parents=True)
        self.index_path = self.base / "idx" / "index.sqlite"
        self.index_path.parent.mkdir(parents=True)
        self.index_path.write_bytes(b"sqlite")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, server, **config_patches):
        patches = {
            "embed_model_key": lambda: "test-model",
            "model_spec": lambda key: {"name": "Test", "dim": 128, "dir": "models/test"},
            "REPO_ROOT": self.repo,
            "rerank_enabled": lambda: False,
            "engine_exe": lambda: self.repo / "engine.exe",
            "kernels_dir": lambda: self.repo / "models" / "test",
            "tokenizer_helper_path": lambda: self.repo / "tokenizer_helper.py",
            "tokenizer_python": lambda: self.repo / "py.exe",
            "engine_lock_path": lambda: self.base / "engine.lock",
            "engine_log_path": lambda: self.base / "engine.log",
            "data_home": lambda: self.base,
        }
        patches.update(config_patches)
        with mock.patch.multiple(config, **patches), mock.patch.object(
            doctor, "_check_tokenizers_import", return_value=(doctor.OK, "tokenizers importable")
        ):
            return doctor.run_doctor(server)

    def test_healthy_workspace_all_ok(self) -> None:
        (self.repo / "engine.exe").write_bytes(b"x")
        (self.repo / "tokenizer_helper.py").write_bytes(b"x")
        (self.repo / "py.exe").write_bytes(b"x")
        (self.repo / "models" / "test" / "kernel.bin").write_bytes(b"x")
        server = _StubServer(self.ws, self.index_path, {"files": 3, "chunks": 10}, _disabled_embedder_status())
        out = self._run(server)
        self.assertIn("rag_doctor:", out)
        self.assertIn("[OK] workspace", out)
        self.assertIn("[OK] index", out)
        self.assertIn("[OK] embed model", out)
        self.assertIn("[OK] embeddings", out)  # disabled -> OK
        self.assertNotIn("[FAIL]", out)

    def test_missing_workspace_is_fail(self) -> None:
        missing = self.base / "gone"
        server = _StubServer(missing, self.index_path, {"files": 0, "chunks": 0}, _disabled_embedder_status())
        out = self._run(server)
        self.assertIn("[FAIL] workspace", out)
        self.assertIn("rag_doctor: FAIL", out)

    def test_missing_index_is_warn(self) -> None:
        server = _StubServer(self.ws, self.base / "nope" / "index.sqlite", {"files": 0, "chunks": 0}, _disabled_embedder_status())
        out = self._run(server)
        self.assertIn("[WARN] index", out)
        self.assertIn("not indexed yet", out)

    def test_unknown_model_is_fail(self) -> None:
        server = _StubServer(self.ws, self.index_path, {"files": 1, "chunks": 1}, _disabled_embedder_status())
        out = self._run(server, model_spec=lambda key: None)
        self.assertIn("[FAIL] embed model", out)

    def test_verdict_header_counts(self) -> None:
        server = _StubServer(self.ws, self.index_path, {"files": 1, "chunks": 1}, _disabled_embedder_status())
        out = self._run(server)
        header = out.splitlines()[0]
        self.assertRegex(header, r"rag_doctor: (OK|WARN|FAIL) · \d+ OK · \d+ WARN · \d+ FAIL")

    def test_log_tail_errors_detected(self) -> None:
        log = self.base / "engine.log"
        log.write_text("starting up\nERROR: kernel load failed\n", encoding="utf-8")
        server = _StubServer(self.ws, self.index_path, {"files": 1, "chunks": 1}, _disabled_embedder_status())
        out = self._run(server)
        self.assertIn("[WARN] engine.log", out)
        self.assertIn("error line(s) in tail", out)

    def test_clean_log_is_ok(self) -> None:
        log = self.base / "engine.log"
        log.write_text("starting up\nall good\n", encoding="utf-8")
        server = _StubServer(self.ws, self.index_path, {"files": 1, "chunks": 1}, _disabled_embedder_status())
        out = self._run(server)
        self.assertIn("[OK] engine.log", out)

    def test_shared_engine_health_checks(self) -> None:
        ok = doctor.check_engine_health(True, {"pid": 1, "model": "m", "dim": 8})
        self.assertEqual(ok["status"], doctor.OK)
        warn = doctor.check_engine_health(True, None, None)
        self.assertEqual(warn["status"], doctor.WARN)
        fail = doctor.check_engine_health(True, None, "boom")
        self.assertEqual(fail["status"], doctor.FAIL)
        disabled = doctor.check_embeddings(False)
        self.assertEqual(len(disabled), 1)
        self.assertEqual(disabled[0]["status"], doctor.OK)
        self.assertEqual(disabled[0]["name"], "embeddings")

    def test_shared_embed_storage_and_summary(self) -> None:
        checks = doctor.check_embed_storage(5, 10, False, "vectors.bin", 0)
        self.assertEqual([c["status"] for c in checks], [doctor.WARN, doctor.WARN])
        summary = doctor.summarize(checks)
        self.assertEqual(summary, {"verdict": "WARN", "ok": 0, "warn": 2, "fail": 0})
        full = doctor.check_embed_storage(10, 10, True, "vectors.bin", 123)
        self.assertEqual([c["status"] for c in full], [doctor.OK, doctor.OK])

    def test_shared_index_check(self) -> None:
        ok = doctor.check_index(self.index_path, {"files": 2, "chunks": 7})
        self.assertEqual(ok["status"], doctor.OK)
        self.assertIn("files=2 chunks=7", ok["detail"])
        unreadable = doctor.check_index(self.index_path, None)
        self.assertEqual(unreadable["status"], doctor.WARN)
        missing = doctor.check_index(self.base / "nope.sqlite", None)
        self.assertEqual(missing["status"], doctor.WARN)
        self.assertIn("not indexed yet", missing["detail"])


if __name__ == "__main__":
    unittest.main()