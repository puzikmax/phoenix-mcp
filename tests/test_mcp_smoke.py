from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from _helpers import ROOT, write

SERVER_MAIN = ROOT / "server" / "npu_rag_mcp" / "__main__.py"


class MCPProcess:
    def __init__(self, workspace: Path, home: Path) -> None:
        env = os.environ.copy()
        env["NPU_RAG_HOME"] = str(home)
        env["NPU_RAG_WORKSPACE"] = str(workspace)
        env["NPU_RAG_WAIT_SECONDS"] = "5"
        # Keep unit/smoke tests deterministic and independent of the NPU daemon.
        env["NPU_RAG_EMBED"] = "0"
        # Deliberately do NOT set PYTHONIOENCODING: the server must emit UTF-8 bytes on
        # stdout even when Windows defaults to cp1251 (OpenCode does not set it either).
        self.proc = subprocess.Popen(
            [sys.executable, str(SERVER_MAIN)],
            cwd=str(workspace),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._lines: "queue.Queue[str | None]" = queue.Queue()
        self._stderr: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()
        self._next_id = 0

    def _read_stdout(self) -> None:
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            self._lines.put(raw.decode("utf-8", errors="replace"))
        self._lines.put(None)

    def _read_stderr(self) -> None:
        assert self.proc.stderr is not None
        for raw in self.proc.stderr:
            self._stderr.append(raw.decode("utf-8", errors="replace"))

    def send(self, obj: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None, timeout: float = 10.0) -> dict:
        self._next_id += 1
        msg_id = self._next_id
        msg: dict = {"jsonrpc": "2.0", "id": msg_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = self._lines.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break
            if line is None:
                raise AssertionError("server closed stdout; stderr:\n" + "".join(self._stderr))
            obj = json.loads(line)
            if obj.get("id") == msg_id:
                return obj
        raise AssertionError(f"timeout waiting for response to {method}; stderr:\n" + "".join(self._stderr))

    def notify(self, method: str, params: dict | None = None) -> None:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for pipe in (self.proc.stdout, self.proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass


class McpSmokeTest(unittest.TestCase):
    def test_end_to_end_stdio(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        ws = base / "ws"
        ws.mkdir()
        home = base / "home"
        write(
            ws / "src" / "kernel_notes.md",
            "# Unified int4 MoE kernel ×\n\n"
            "The npu weights registry keeps tensors in weight BOs with a budget.\n"
            "Веса моделей хранятся в BO на NPU.\n",
        )
        write(ws / "src" / "helper.py", "def loadModelRegistry():\n    return {}\n")

        proc = MCPProcess(ws, home)
        self.addCleanup(proc.close)

        init = proc.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "smoke-test", "version": "0"},
            },
        )
        self.assertIn("result", init)
        self.assertEqual(init["result"]["serverInfo"]["name"], "npu-rag-mcp")
        self.assertIn("tools", init["result"]["capabilities"])
        self.assertIn("rag_search", init["result"]["instructions"])
        proc.notify("notifications/initialized")

        ping = proc.request("ping")
        self.assertEqual(ping["result"], {})

        tools = proc.request("tools/list")
        names = [t["name"] for t in tools["result"]["tools"]]
        self.assertEqual(
            names,
            [
                "rag_search",
                "rag_index",
                "rag_status",
                "rag_read",
                "rag_outline",
                "rag_related",
                "rag_diff",
                "rag_doctor",
                "rag_cleanup",
                "rag_stats",
            ],
        )
        for t in tools["result"]["tools"]:
            self.assertEqual(t["inputSchema"]["type"], "object")
        search_tool = next(t for t in tools["result"]["tools"] if t["name"] == "rag_search")
        extra_schema = search_tool["inputSchema"]["properties"]["extra_workspaces"]
        self.assertEqual(extra_schema["type"], "array")
        self.assertEqual(extra_schema["items"], {"type": "string"})
        search_props = search_tool["inputSchema"]["properties"]
        self.assertEqual(search_props["mode"]["enum"], ["hybrid", "lexical", "semantic"])
        self.assertEqual(search_props["min_score"]["type"], "number")
        self.assertEqual(search_props["glob"]["type"], "string")
        self.assertEqual(search_props["max_chars"]["type"], "integer")
        read_tool = next(t for t in tools["result"]["tools"] if t["name"] == "rag_read")
        self.assertEqual(read_tool["inputSchema"]["required"], ["path"])

        # Status works immediately (before indexing finishes).
        status = proc.request("tools/call", {"name": "rag_status", "arguments": {}})
        self.assertFalse(status["result"]["isError"])
        status_text = status["result"]["content"][0]["text"]
        self.assertIn("workspace:", status_text)
        self.assertIn("embeddings: disabled", status_text)
        self.assertIn("engine: disabled", status_text)

        # Trigger indexing explicitly.
        idx = proc.request("tools/call", {"name": "rag_index", "arguments": {}})
        self.assertFalse(idx["result"]["isError"])

        # Poll search until the index is ready (initial scan is automatic, but be robust).
        deadline = time.time() + 15
        text = ""
        while time.time() < deadline:
            res = proc.request("tools/call", {"name": "rag_search", "arguments": {"query": "weight budget", "k": 4}})
            self.assertIn("result", res)
            self.assertFalse(res["result"]["isError"])
            text = res["result"]["content"][0]["text"]
            if "src/kernel_notes.md" in text:
                break
            time.sleep(0.2)
        self.assertIn("src/kernel_notes.md", text, text)

        # Non-ASCII (Cyrillic + symbols) must survive JSON encoding on a cp1251 console.
        self.assertIn("×", text)
        res = proc.request("tools/call", {"name": "rag_search", "arguments": {"query": "веса хранятся"}})
        self.assertFalse(res["result"]["isError"])
        self.assertIn("src/kernel_notes.md", res["result"]["content"][0]["text"])

        # CamelCase query against snake/camel identifier.
        res = proc.request("tools/call", {"name": "rag_search", "arguments": {"query": "loadModelRegistry"}})
        text = res["result"]["content"][0]["text"]
        self.assertIn("src/helper.py", text, text)

        # Stage 3.1: new rag_search parameters.
        res = proc.request(
            "tools/call",
            {"name": "rag_search", "arguments": {"query": "weight budget", "mode": "lexical"}},
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("BM25 lexical", res["result"]["content"][0]["text"])
        res = proc.request(
            "tools/call",
            {"name": "rag_search", "arguments": {"query": "weight budget", "glob": "src/*.md"}},
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("src/kernel_notes.md", res["result"]["content"][0]["text"])
        res = proc.request(
            "tools/call",
            {"name": "rag_search", "arguments": {"query": "weight budget", "max_chars": 40}},
        )
        self.assertFalse(res["result"]["isError"])
        res = proc.request(
            "tools/call",
            {"name": "rag_search", "arguments": {"query": "weight", "min_score": 0.5}},
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("min_score ignored", res["result"]["content"][0]["text"])

        # Stage 3.3: rag_read — full file, line range, containment, binary refusal.
        res = proc.request("tools/call", {"name": "rag_read", "arguments": {"path": "src/helper.py"}})
        self.assertFalse(res["result"]["isError"])
        self.assertIn("def loadModelRegistry():", res["result"]["content"][0]["text"])
        res = proc.request(
            "tools/call",
            {"name": "rag_read", "arguments": {"path": "src/helper.py", "start": 1, "end": 1}},
        )
        self.assertIn("1: def loadModelRegistry():", res["result"]["content"][0]["text"])
        res = proc.request("tools/call", {"name": "rag_read", "arguments": {"path": "../outside.txt"}})
        self.assertTrue(res["result"]["isError"])
        self.assertIn("outside the workspace", res["result"]["content"][0]["text"])
        (ws / "src" / "blob.dat").write_bytes(b"abc\x00def\x00")
        res = proc.request("tools/call", {"name": "rag_read", "arguments": {"path": "src/blob.dat"}})
        self.assertTrue(res["result"]["isError"])
        self.assertIn("binary file", res["result"]["content"][0]["text"])

        # Stage 3.7: navigation tools.
        res = proc.request(
            "tools/call",
            {"name": "rag_outline", "arguments": {"path": "src/helper.py"}},
        )
        self.assertFalse(res["result"]["isError"])
        outline_text = res["result"]["content"][0]["text"]
        self.assertIn("rag_outline:", outline_text)
        self.assertIn("loadModelRegistry", outline_text)
        res = proc.request(
            "tools/call",
            {"name": "rag_related", "arguments": {"path": "src/helper.py", "line": 1}},
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("rag_related src/helper.py", res["result"]["content"][0]["text"])
        res = proc.request(
            "tools/call",
            {"name": "rag_diff", "arguments": {"mode": "index"}},
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("rag_diff:", res["result"]["content"][0]["text"])

        # Stage 3.5/3.6: doctor checklist and cleanup dry-run (nothing deleted).
        res = proc.request("tools/call", {"name": "rag_doctor", "arguments": {}})
        self.assertFalse(res["result"]["isError"])
        self.assertIn("rag_doctor:", res["result"]["content"][0]["text"])
        res = proc.request("tools/call", {"name": "rag_cleanup", "arguments": {}})
        self.assertFalse(res["result"]["isError"])
        self.assertIn("rag_cleanup:", res["result"]["content"][0]["text"])

        # Token-savings stats tool (recorded calls from this session).
        res = proc.request("tools/call", {"name": "rag_stats", "arguments": {}})
        self.assertFalse(res["result"]["isError"])
        stats_text = res["result"]["content"][0]["text"]
        self.assertIn("rag_stats:", stats_text)
        self.assertIn("usage_log:", stats_text)
        self.assertIn("calls:", stats_text)
        res = proc.request(
            "tools/call", {"name": "rag_stats", "arguments": {"all_workspaces": True}}
        )
        self.assertFalse(res["result"]["isError"])
        self.assertIn("scope: all workspaces", res["result"]["content"][0]["text"])

        # Tool error is reported with isError=true, server stays alive.
        res = proc.request("tools/call", {"name": "rag_search", "arguments": {"query": ""}})
        self.assertTrue(res["result"]["isError"])
        res = proc.request(
            "tools/call",
            {"name": "rag_search", "arguments": {"query": "load", "extra_workspaces": [123]}},
        )
        self.assertTrue(res["result"]["isError"])
        res = proc.request("tools/call", {"name": "no_such_tool", "arguments": {}})
        self.assertTrue(res["result"]["isError"])

        # Unknown method -> JSON-RPC error, no crash.
        res = proc.request("bogus/method")
        self.assertIn("error", res)
        self.assertEqual(res["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
