"""HTTP client + auto-start for the local npu-encoder daemon (stdlib only)."""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

from . import config


class EngineError(RuntimeError):
    """Raised when the engine is unavailable or rejects a request."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _FileLock:
    """Cross-process advisory lock (msvcrt on Windows, fcntl elsewhere)."""

    def __init__(self, path: Path, timeout: float) -> None:
        self.path = Path(path)
        self.timeout = max(0.1, float(timeout))
        self._fd: int | None = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
        except OSError:
            pass
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._fd = fd
                return True
            except OSError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    return False
                time.sleep(0.05)

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is None:
            return
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


class EngineClient:
    """Thin JSON-over-HTTP client for npu-encoder on 127.0.0.1."""

    def __init__(self, url: str | None = None) -> None:
        raw = url if url is not None else config.engine_url()
        self.url = raw.rstrip("/")
        parts = urlsplit(self.url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError(f"invalid NPU_RAG_ENGINE_URL: {raw!r}")
        self.host = parts.hostname
        self.port = parts.port or 80

    # -- low-level --------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None,
        timeout: float,
    ) -> tuple[int, dict]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            status = resp.status
        except Exception as exc:  # noqa: BLE001
            raise EngineError(f"engine {method} {path} failed: {type(exc).__name__}: {exc}") from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            data = {"ok": False, "error": raw.decode("utf-8", errors="replace")[:500]}
        if not isinstance(data, dict):
            data = {"ok": False, "error": "invalid JSON response"}
        if status >= 400 or not data.get("ok"):
            msg = str(data.get("error") or f"HTTP {status}")
            raise EngineError(msg, status=status)
        return status, data

    # -- public API -------------------------------------------------------

    def health(self, timeout: float | None = None) -> dict | None:
        """Returns /health JSON, or None if the daemon is not reachable/ready."""
        try:
            _, data = self._request(
                "GET", "/health", None, timeout if timeout is not None else config.engine_quick_timeout()
            )
        except Exception:  # noqa: BLE001
            return None
        if not data.get("ok") or not data.get("loaded", True):
            return None
        return data

    def embed(self, inputs: list[list[int]], timeout: float | None = None) -> dict:
        return self._request(
            "POST",
            "/embed",
            {"inputs": inputs},
            timeout if timeout is not None else config.engine_http_timeout(),
        )[1]

    def search(
        self,
        sidecar: str | Path,
        query_input_ids: list[int],
        k: int,
        timeout: float | None = None,
    ) -> dict:
        return self._request(
            "POST",
            "/search",
            {"sidecar": str(sidecar), "query_input_ids": query_input_ids, "k": int(k)},
            timeout if timeout is not None else config.engine_search_timeout(),
        )[1]

    def rerank(self, inputs: list[list[int]], timeout: float | None = None) -> dict:
        return self._request(
            "POST",
            "/rerank",
            {"inputs": inputs},
            timeout if timeout is not None else config.rerank_timeout(),
        )[1]

    # -- auto-start -------------------------------------------------------

    def build_start_command(
        self,
        model_spec: dict,
        *,
        exe: Path,
        kernels_dir: Path,
        with_reranker: bool | None = None,
        reranker_dir: Path | None = None,
    ) -> list[str]:
        """Builds the daemon argv, including explicit reranker loading flags."""
        model_dir = config.REPO_ROOT / str(model_spec["dir"])
        cmd = [
            str(exe),
            "--model-dir",
            str(model_dir),
            "--kernels-dir",
            str(kernels_dir),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        use_reranker = config.rerank_enabled() if with_reranker is None else bool(with_reranker)
        if use_reranker:
            rdir = Path(reranker_dir) if reranker_dir is not None else config.reranker_dir()
            if rdir.is_dir():
                cmd.extend(["--reranker-dir", str(rdir)])
            else:
                # Missing model must not abort embedding startup; /rerank stays off.
                cmd.append("--no-reranker")
        else:
            cmd.append("--no-reranker")
        return cmd

    def ensure(
        self,
        model_spec: dict,
        *,
        autostart: bool | None = None,
        exe: Path | None = None,
        kernels_dir: Path | None = None,
        start_timeout: float | None = None,
        log_path: Path | None = None,
        lock_path: Path | None = None,
        with_reranker: bool | None = None,
        reranker_dir: Path | None = None,
    ) -> dict:
        """Returns /health, spawning the daemon if needed (one per machine)."""
        health = self.health()
        if health is not None:
            return health
        if not (config.engine_autostart() if autostart is None else autostart):
            raise EngineError("engine not running (autostart disabled)")
        exe = exe if exe is not None else config.engine_exe()
        kernels_dir = kernels_dir if kernels_dir is not None else config.kernels_dir()
        start_timeout = start_timeout if start_timeout is not None else config.engine_start_timeout()
        log_path = log_path if log_path is not None else config.engine_log_path()
        lock_path = lock_path if lock_path is not None else config.engine_lock_path()
        if not exe.is_file():
            raise EngineError(f"engine executable not found: {exe}")
        model_dir = config.REPO_ROOT / str(model_spec["dir"])
        if not model_dir.is_dir():
            raise EngineError(f"model directory not found: {model_dir}")

        with _FileLock(lock_path, start_timeout + 1.0) as acquired:
            if not acquired:
                raise EngineError("timed out waiting for engine startup lock")
            # Another MCP process may have started the engine while we waited.
            health = self.health()
            if health is not None:
                return health
            log_path.parent.mkdir(parents=True, exist_ok=True)
            cmd = self.build_start_command(
                model_spec,
                exe=exe,
                kernels_dir=kernels_dir,
                with_reranker=with_reranker,
                reranker_dir=reranker_dir,
            )
            creationflags = 0
            if os.name == "nt":
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
            try:
                with open(log_path, "ab") as logf:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=logf,
                        stderr=logf,
                        creationflags=creationflags,
                        close_fds=True,
                    )
            except Exception as exc:  # noqa: BLE001
                raise EngineError(f"failed to spawn engine: {exc}") from exc
            deadline = time.monotonic() + start_timeout
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    tail = _log_tail(log_path)
                    raise EngineError(f"engine exited during startup (code {rc}): {tail}")
                health = self.health(timeout=min(1.0, config.engine_quick_timeout()))
                if health is not None:
                    return health
                time.sleep(0.1)
            raise EngineError(f"engine did not become ready within {start_timeout:.1f}s (see {log_path})")


def _log_tail(path: Path, max_chars: int = 600) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    text = data[-max_chars:].decode("utf-8", errors="replace").strip()
    return text.replace("\r", "").replace("\n", " | ")
