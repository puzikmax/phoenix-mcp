"""Client for the persistent tokenizer helper subprocess (stdlib only)."""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
from pathlib import Path

from . import config


class TokenizerError(RuntimeError):
    pass


class _HelperDied(RuntimeError):
    pass


class TokenizerClient:
    """Lazily spawns `server/tokenizer_helper.py` and sends JSON-lines requests."""

    def __init__(self, python: Path | None = None, helper: Path | None = None) -> None:
        self._python = python
        self._helper = helper
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._stdout_q: queue.Queue[str | None] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=20)
        self._loaded: tuple[str, int] | None = None

    # -- process management ----------------------------------------------

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._stop_locked()
        python = self._python if self._python is not None else config.tokenizer_python()
        helper = self._helper if self._helper is not None else config.tokenizer_helper_path()
        if not Path(helper).is_file():
            raise TokenizerError(f"tokenizer helper not found: {helper}")
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [str(python), "-u", str(helper)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
        except Exception as exc:  # noqa: BLE001
            raise TokenizerError(f"failed to spawn tokenizer helper: {exc}") from exc
        q: queue.Queue[str | None] = queue.Queue()
        self._proc = proc
        self._stdout_q = q
        self._stderr_tail.clear()
        self._loaded = None

        def read_stdout() -> None:
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    q.put(line)
            except Exception:
                pass
            finally:
                q.put(None)

        def read_stderr() -> None:
            try:
                assert proc.stderr is not None
                for line in proc.stderr:
                    self._stderr_tail.append(line.rstrip())
            except Exception:
                pass

        threading.Thread(target=read_stdout, name="npu-rag-tok-out", daemon=True).start()
        threading.Thread(target=read_stderr, name="npu-rag-tok-err", daemon=True).start()

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._stdout_q = None
        self._loaded = None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        for pipe in (proc.stdout, proc.stderr):
            try:
                if pipe:
                    pipe.close()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    # -- protocol ---------------------------------------------------------

    def _rpc_locked(self, req: dict, timeout: float) -> dict:
        proc = self._proc
        q = self._stdout_q
        if proc is None or q is None or proc.poll() is not None:
            raise _HelperDied("tokenizer helper is not running")
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n")
            proc.stdin.flush()
        except Exception as exc:  # noqa: BLE001
            raise _HelperDied(f"tokenizer helper write failed: {exc}") from exc
        try:
            line = q.get(timeout=timeout)
        except queue.Empty as exc:
            raise TokenizerError(f"tokenizer helper timed out after {timeout:.1f}s") from exc
        if line is None:
            tail = " | ".join(list(self._stderr_tail)[-5:])
            raise _HelperDied(f"tokenizer helper exited unexpectedly: {tail}")
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TokenizerError(f"invalid tokenizer helper response: {line[:200]!r}") from exc
        if not isinstance(resp, dict):
            raise TokenizerError("invalid tokenizer helper response (not an object)")
        if not resp.get("ok"):
            raise TokenizerError(str(resp.get("error") or "tokenizer helper error"))
        return resp

    def encode(
        self,
        texts: list[str],
        prefix: str,
        model_key: str,
        max_tokens: int,
        timeout: float = 120.0,
    ) -> list[list[int]]:
        spec = config.model_spec(model_key)
        if spec is None:
            raise TokenizerError(f"unknown embedding model: {model_key!r}")
        model_dir = str(config.REPO_ROOT / str(spec["dir"]))
        max_tokens = int(max_tokens)
        if not texts:
            return []
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    self._start_locked()
                    loaded = (model_dir, max_tokens)
                    if self._loaded != loaded:
                        self._rpc_locked(
                            {"cmd": "load", "model_dir": model_dir, "max_tokens": max_tokens},
                            timeout=max(30.0, timeout),
                        )
                        self._loaded = loaded
                    resp = self._rpc_locked(
                        {"cmd": "encode", "texts": list(texts), "prefix": prefix}, timeout=timeout
                    )
                    ids = resp.get("ids")
                    if not isinstance(ids, list) or len(ids) != len(texts):
                        raise TokenizerError("tokenizer helper returned a malformed ids list")
                    out: list[list[int]] = []
                    for seq in ids:
                        if not isinstance(seq, list) or not seq:
                            raise TokenizerError("tokenizer helper returned an empty sequence")
                        out.append([int(t) for t in seq])
                    return out
                except _HelperDied as exc:
                    last_exc = exc
                    self._stop_locked()
                    if attempt == 1:
                        break
            raise TokenizerError(str(last_exc) if last_exc else "tokenizer helper failed")

    def encode_rerank(
        self,
        query: str,
        documents: list[str],
        *,
        instruction: str,
        model_dir: str | Path,
        max_tokens: int,
        bucket_tokens: int = 0,
        bucket_slack: int = 0,
        timeout: float = 120.0,
    ) -> list[list[int]]:
        """Tokenizes query/document pairs with the reranker chat template."""
        if not documents:
            return []
        req = {
            "cmd": "encode_rerank",
            "model_dir": str(model_dir),
            "max_tokens": int(max_tokens),
            "instruction": str(instruction),
            "query": str(query),
            "documents": list(documents),
            "bucket_tokens": int(bucket_tokens),
            "bucket_slack": int(bucket_slack),
        }
        with self._lock:
            last_exc: Exception | None = None
            for attempt in range(2):
                try:
                    self._start_locked()
                    resp = self._rpc_locked(req, timeout=timeout)
                    ids = resp.get("ids")
                    if not isinstance(ids, list) or len(ids) != len(documents):
                        raise TokenizerError("tokenizer helper returned a malformed ids list")
                    out: list[list[int]] = []
                    for seq in ids:
                        if not isinstance(seq, list) or not seq:
                            raise TokenizerError("tokenizer helper returned an empty sequence")
                        out.append([int(t) for t in seq])
                    return out
                except _HelperDied as exc:
                    last_exc = exc
                    self._stop_locked()
                    if attempt == 1:
                        break
            raise TokenizerError(str(last_exc) if last_exc else "tokenizer helper failed")
