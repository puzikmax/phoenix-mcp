"""`rag_doctor` — read-only self-diagnostics checklist (OK/WARN/FAIL + hints).

Never starts the engine, never writes to the index; reuses `embedder.status()`
and a plain `GET /health` probe. Stdlib only.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from . import config
from .engine_client import EngineClient

OK = "OK"
WARN = "WARN"
FAIL = "FAIL"

_LOG_ERROR_MARKERS = ("error", "traceback", "fatal", "exception", "failed")


def _fmt(status: str, name: str, detail: str, hint: str = "") -> str:
    line = f"[{status}] {name}: {detail}"
    if hint:
        line += f" — {hint}"
    return line


def _check_tokenizers_import(py: Path, timeout: float = 15.0) -> tuple[str, str]:
    """Run `python -c "import tokenizers"`; returns (status, detail)."""
    try:
        proc = subprocess.run(
            [str(py), "-c", "import tokenizers"],
            capture_output=True,
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        return WARN, f"cannot run {py} ({type(exc).__name__})"
    if proc.returncode == 0:
        return OK, "tokenizers importable"
    err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
    tail = err[-1] if err else f"exit {proc.returncode}"
    return WARN, f"tokenizers not importable ({tail})"


def _log_tail_errors(log_path: Path, max_bytes: int = 8192) -> tuple[str, str]:
    """Scan the tail of engine.log for error markers; returns (status, detail)."""
    if not log_path.is_file():
        return OK, "no engine.log yet"
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            tail = fh.read().decode("utf-8", errors="replace")
    except OSError as exc:
        return WARN, f"cannot read engine.log ({type(exc).__name__})"
    bad = [
        line.strip()
        for line in tail.splitlines()
        if line.strip() and any(m in line.lower() for m in _LOG_ERROR_MARKERS)
    ]
    if not bad:
        return OK, f"tail {min(size, max_bytes)} bytes clean"
    return WARN, f"{len(bad)} error line(s) in tail; last: {bad[-1][:160]}"


def run_doctor(server: Any) -> str:
    """Build the full checklist for `server` (an RAGServer instance)."""
    lines: list[str] = []
    statuses: list[str] = []

    def add(status: str, name: str, detail: str, hint: str = "") -> None:
        statuses.append(status)
        lines.append(_fmt(status, name, detail, hint))

    root: Path = server.root
    # -- config ------------------------------------------------------------
    if root.is_dir():
        add(OK, "workspace", str(root))
    else:
        add(FAIL, "workspace", f"{root} missing", "set NPU_RAG_WORKSPACE or start the server in the project directory")

    db = server.index_path
    stats: dict[str, int] | None = None
    try:
        stats = server.store.stats()
    except Exception:  # noqa: BLE001
        pass
    if db.is_file() and stats is not None:
        add(OK, "index", f"{db} · files={stats['files']} chunks={stats['chunks']}")
    elif db.is_file():
        add(WARN, "index", f"{db} exists but stats unreadable", "try rag_status; rebuild with rag_index rebuild=true if corrupted")
    else:
        add(WARN, "index", "not indexed yet", "run rag_index to build the index")

    model_key = config.embed_model_key()
    spec = config.model_spec(model_key)
    if spec is not None:
        add(OK, "embed model", f"{model_key} ({spec['name']}, dim={spec['dim']})")
        model_dir = config.REPO_ROOT / str(spec["dir"])
        if model_dir.is_dir():
            add(OK, "model dir", str(model_dir))
        else:
            add(FAIL, "model dir", f"{model_dir} missing", "download the model or set NPU_RAG_EMBED_MODEL to an available one")
    else:
        add(FAIL, "embed model", f"unknown NPU_RAG_EMBED_MODEL={model_key!r}", "use one of: " + ", ".join(sorted(config.MODEL_SPECS)))

    rr = server.embedder.status().get("rerank") or {}
    if not config.rerank_enabled():
        add(OK, "rerank", "disabled (NPU_RAG_RERANK=0)")
    elif rr.get("dir_exists"):
        add(OK, "rerank", f"{rr.get('model')} · dir={rr.get('dir')}")
    else:
        add(WARN, "rerank", f"model dir missing: {rr.get('dir')}", "download Qwen3-Reranker-0.6B or set NPU_RAG_RERANK=0")

    # -- engine ------------------------------------------------------------
    exe = config.engine_exe()
    if exe.is_file():
        add(OK, "engine exe", str(exe))
    else:
        add(WARN, "engine exe", f"{exe} missing", "build the engine (engine/build/win/Release) or set NPU_RAG_ENGINE_EXE")

    kdir = config.kernels_dir()
    if kdir.is_dir() and any(kdir.iterdir()):
        add(OK, "kernels dir", str(kdir))
    else:
        add(WARN, "kernels dir", f"{kdir} missing/empty", "build kernels or set NPU_RAG_KERNELS_DIR")

    helper = config.tokenizer_helper_path()
    if helper.is_file():
        add(OK, "tokenizer helper", str(helper))
    else:
        add(FAIL, "tokenizer helper", f"{helper} missing", "restore server/tokenizer_helper.py")

    tpy = config.tokenizer_python()
    if tpy.is_file():
        status, detail = _check_tokenizers_import(tpy)
        add(status, "tokenizer python", f"{tpy} · {detail}", "" if status == OK else "pip install tokenizers into the fastflow venv or set NPU_RAG_TOKENIZER_PYTHON")
    else:
        add(WARN, "tokenizer python", f"{tpy} missing", "set NPU_RAG_TOKENIZER_PYTHON to a python with tokenizers")

    es = server.embedder.status()
    if not es["enabled"]:
        add(OK, "embeddings", "disabled (NPU_RAG_EMBED=0); lexical search only")
    else:
        health = es.get("engine_health")
        if isinstance(health, dict):
            add(OK, "engine /health", f"running pid={health.get('pid')} model={health.get('model')} dim={health.get('dim')}")
        else:
            probe = EngineClient().health(timeout=2.0)
            if isinstance(probe, dict):
                add(OK, "engine /health", f"running pid={probe.get('pid')} model={probe.get('model')} dim={probe.get('dim')}")
            elif es.get("last_error"):
                add(FAIL, "engine /health", f"not running; last error: {es['last_error']}", "check engine.log; rag_index retries autostart")
            else:
                add(WARN, "engine /health", "not running", "autostart will launch it on the first search/index")

        embedded = int(es["embedded"])
        total = int(es["total"])
        if total == 0:
            add(OK, "embed coverage", "no chunks yet")
        elif embedded >= total:
            add(OK, "embed coverage", f"{embedded}/{total} (100%)")
        else:
            add(WARN, "embed coverage", f"{embedded}/{total} ({100.0 * embedded / total:.1f}%)", "backfill runs in the background; poll rag_status")

        if es["sidecar_exists"]:
            add(OK, "sidecar", f"{es['sidecar_path']} · {es['sidecar_size']} bytes")
        else:
            add(WARN, "sidecar", "missing", "created during the first embedding backfill")

    lock = config.engine_lock_path()
    if lock.exists():
        try:
            age = time.time() - lock.stat().st_mtime
            add(OK, "engine.lock", f"{lock} (age {age:.0f}s)")
        except OSError:
            add(WARN, "engine.lock", f"{lock} exists but stat failed")
    else:
        add(OK, "engine.lock", "absent (no engine session)")

    status, detail = _log_tail_errors(config.engine_log_path())
    add(status, "engine.log", detail, "" if status == OK else "inspect the full log; restart the engine if errors repeat")

    try:
        usage = shutil.disk_usage(config.data_home())
        free_gb = usage.free / (1024**3)
        if free_gb >= 5.0:
            add(OK, "disk", f"{free_gb:.1f} GB free on {config.data_home()}")
        elif free_gb >= 1.0:
            add(WARN, "disk", f"{free_gb:.1f} GB free", "run rag_cleanup to remove orphaned indexes")
        else:
            add(FAIL, "disk", f"{free_gb:.2f} GB free", "free space urgently; run rag_cleanup")
    except OSError as exc:
        add(WARN, "disk", f"cannot check ({type(exc).__name__})")

    n_ok = statuses.count(OK)
    n_warn = statuses.count(WARN)
    n_fail = statuses.count(FAIL)
    verdict = "FAIL" if n_fail else ("WARN" if n_warn else "OK")
    header = f"rag_doctor: {verdict} · {n_ok} OK · {n_warn} WARN · {n_fail} FAIL"
    return "\n".join([header] + lines)