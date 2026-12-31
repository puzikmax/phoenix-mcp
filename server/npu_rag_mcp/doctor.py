"""`rag_doctor` — read-only self-diagnostics checklist (OK/WARN/FAIL + hints).

Never starts the engine, never writes to the index; reuses `embedder.status()`
and a plain `GET /health` probe. Stdlib only.

The individual checks are exposed as pure read-only helpers (dicts with
``status``/``name``/``detail``/``hint``) so other read-only consumers — e.g.
``tools/opencode_monitor.pyw`` — can reuse the exact same checklist without an
``RAGServer`` instance.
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


def _mk(status: str, name: str, detail: str, hint: str = "") -> dict[str, str]:
    return {"status": status, "name": name, "detail": detail, "hint": hint}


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


def check_tokenizers_import(py: Path, timeout: float = 15.0) -> tuple[str, str]:
    """Public wrapper for read-only consumers that cache the probe result."""
    return _check_tokenizers_import(py, timeout)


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


# ---------------------------------------------------------------------------
# Pure read-only checks (shared by rag_doctor and the monitor)
# ---------------------------------------------------------------------------

def check_workspace(root: Path) -> dict[str, str]:
    if root.is_dir():
        return _mk(OK, "workspace", str(root))
    return _mk(
        FAIL,
        "workspace",
        f"{root} missing",
        "set NPU_RAG_WORKSPACE or start the server in the project directory",
    )


def check_index(db_path: Path | None, stats: dict[str, int] | None) -> dict[str, str]:
    if db_path is not None and db_path.is_file() and stats is not None:
        return _mk(
            OK,
            "index",
            f"{db_path} · files={stats.get('files', 0)} chunks={stats.get('chunks', 0)}",
        )
    if db_path is not None and db_path.is_file():
        return _mk(
            WARN,
            "index",
            f"{db_path} exists but stats unreadable",
            "try rag_status; rebuild with rag_index rebuild=true if corrupted",
        )
    return _mk(
        WARN,
        "index",
        "not indexed yet",
        "run rag_index to build the index",
    )


def check_models() -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    model_key = config.embed_model_key()
    spec = config.model_spec(model_key)
    if spec is not None:
        out.append(
            _mk(OK, "embed model", f"{model_key} ({spec['name']}, dim={spec['dim']})")
        )
        model_dir = config.REPO_ROOT / str(spec["dir"])
        if model_dir.is_dir():
            out.append(_mk(OK, "model dir", str(model_dir)))
        else:
            out.append(
                _mk(
                    FAIL,
                    "model dir",
                    f"{model_dir} missing",
                    "download the model or set NPU_RAG_EMBED_MODEL to an available one",
                )
            )
    else:
        out.append(
            _mk(
                FAIL,
                "embed model",
                f"unknown NPU_RAG_EMBED_MODEL={model_key!r}",
                "use one of: " + ", ".join(sorted(config.MODEL_SPECS)),
            )
        )

    if not config.rerank_enabled():
        out.append(_mk(OK, "rerank", "disabled (NPU_RAG_RERANK=0)"))
    else:
        rdir = config.reranker_dir()
        if rdir.is_dir():
            out.append(
                _mk(OK, "rerank", f"{config.reranker_model_name()} · dir={rdir}")
            )
        else:
            out.append(
                _mk(
                    WARN,
                    "rerank",
                    f"model dir missing: {rdir}",
                    "download Qwen3-Reranker-0.6B or set NPU_RAG_RERANK=0",
                )
            )
    return out


def check_engine_tools(
    tokenizer_result: tuple[str, str] | None = None,
) -> list[dict[str, str]]:
    """Check engine exe, kernels dir, tokenizer helper and tokenizer python."""
    out: list[dict[str, str]] = []

    exe = config.engine_exe()
    if exe.is_file():
        out.append(_mk(OK, "engine exe", str(exe)))
    else:
        out.append(
            _mk(
                WARN,
                "engine exe",
                f"{exe} missing",
                "build the engine (engine/build/win/Release) or set NPU_RAG_ENGINE_EXE",
            )
        )

    kdir = config.kernels_dir()
    if kdir.is_dir() and any(kdir.iterdir()):
        out.append(_mk(OK, "kernels dir", str(kdir)))
    else:
        out.append(
            _mk(
                WARN,
                "kernels dir",
                f"{kdir} missing/empty",
                "build kernels or set NPU_RAG_KERNELS_DIR",
            )
        )

    helper = config.tokenizer_helper_path()
    if helper.is_file():
        out.append(_mk(OK, "tokenizer helper", str(helper)))
    else:
        out.append(
            _mk(
                FAIL,
                "tokenizer helper",
                f"{helper} missing",
                "restore server/tokenizer_helper.py",
            )
        )

    tpy = config.tokenizer_python()
    if tpy.is_file():
        status, detail = (
            tokenizer_result
            if tokenizer_result is not None
            else _check_tokenizers_import(tpy)
        )
        out.append(
            _mk(
                status,
                "tokenizer python",
                f"{tpy} · {detail}",
                "" if status == OK else "pip install tokenizers into the fastflow venv or set NPU_RAG_TOKENIZER_PYTHON",
            )
        )
    else:
        out.append(
            _mk(
                WARN,
                "tokenizer python",
                f"{tpy} missing",
                "set NPU_RAG_TOKENIZER_PYTHON to a python with tokenizers",
            )
        )
    return out


def check_engine_health(
    enabled: bool,
    health: dict | None = None,
    last_error: str | None = None,
) -> dict[str, str]:
    if not enabled:
        return _mk(OK, "embeddings", "disabled (NPU_RAG_EMBED=0); lexical search only")
    if isinstance(health, dict):
        return _mk(
            OK,
            "engine /health",
            f"running pid={health.get('pid')} model={health.get('model')} dim={health.get('dim')}",
        )
    if last_error:
        return _mk(
            FAIL,
            "engine /health",
            f"not running; last error: {last_error}",
            "check engine.log; rag_index retries autostart",
        )
    return _mk(
        WARN,
        "engine /health",
        "not running",
        "autostart will launch it on the first search/index",
    )


def check_embed_storage(
    embedded: int,
    total: int,
    sidecar_exists: bool,
    sidecar_path: str,
    sidecar_size: int,
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if total == 0:
        out.append(_mk(OK, "embed coverage", "no chunks yet"))
    elif embedded >= total:
        out.append(_mk(OK, "embed coverage", f"{embedded}/{total} (100%)"))
    else:
        out.append(
            _mk(
                WARN,
                "embed coverage",
                f"{embedded}/{total} ({100.0 * embedded / total:.1f}%)",
                "backfill runs in the background; poll rag_status",
            )
        )
    if sidecar_exists:
        out.append(_mk(OK, "sidecar", f"{sidecar_path} · {sidecar_size} bytes"))
    else:
        out.append(
            _mk(
                WARN,
                "sidecar",
                "missing",
                "created during the first embedding backfill",
            )
        )
    return out


def check_embeddings(
    enabled: bool,
    health: dict | None = None,
    last_error: str | None = None,
    embedded: int = 0,
    total: int = 0,
    sidecar_exists: bool = False,
    sidecar_path: str = "",
    sidecar_size: int = 0,
) -> list[dict[str, str]]:
    out = [check_engine_health(enabled, health, last_error)]
    if not enabled:
        return out
    out.extend(
        check_embed_storage(
            embedded, total, sidecar_exists, sidecar_path, sidecar_size
        )
    )
    return out


def check_runtime_state() -> list[dict[str, str]]:
    """Check engine.lock, engine.log tail errors and free disk space."""
    out: list[dict[str, str]] = []
    lock = config.engine_lock_path()
    if lock.exists():
        try:
            age = time.time() - lock.stat().st_mtime
            out.append(_mk(OK, "engine.lock", f"{lock} (age {age:.0f}s)"))
        except OSError:
            out.append(_mk(WARN, "engine.lock", f"{lock} exists but stat failed"))
    else:
        out.append(_mk(OK, "engine.lock", "absent (no engine session)"))

    status, detail = _log_tail_errors(config.engine_log_path())
    out.append(
        _mk(
            status,
            "engine.log",
            detail,
            "" if status == OK else "inspect the full log; restart the engine if errors repeat",
        )
    )

    try:
        usage = shutil.disk_usage(config.data_home())
        free_gb = usage.free / (1024**3)
        if free_gb >= 5.0:
            out.append(_mk(OK, "disk", f"{free_gb:.1f} GB free on {config.data_home()}"))
        elif free_gb >= 1.0:
            out.append(
                _mk(
                    WARN,
                    "disk",
                    f"{free_gb:.1f} GB free",
                    "run rag_cleanup to remove orphaned indexes",
                )
            )
        else:
            out.append(
                _mk(
                    FAIL,
                    "disk",
                    f"{free_gb:.2f} GB free",
                    "free space urgently; run rag_cleanup",
                )
            )
    except OSError as exc:
        out.append(_mk(WARN, "disk", f"cannot check ({type(exc).__name__})"))
    return out


def summarize(checks: list[dict[str, str]]) -> dict[str, Any]:
    statuses = [str(c.get("status") or "") for c in checks]
    n_ok = statuses.count(OK)
    n_warn = statuses.count(WARN)
    n_fail = statuses.count(FAIL)
    verdict = "FAIL" if n_fail else ("WARN" if n_warn else "OK")
    return {"verdict": verdict, "ok": n_ok, "warn": n_warn, "fail": n_fail}


def format_check(check: dict[str, str]) -> str:
    return _fmt(
        str(check.get("status") or ""),
        str(check.get("name") or ""),
        str(check.get("detail") or ""),
        str(check.get("hint") or ""),
    )


def run_doctor(server: Any) -> str:
    """Build the full checklist for `server` (an RAGServer instance)."""
    checks: list[dict[str, str]] = []

    root: Path = server.root
    checks.append(check_workspace(root))

    db = server.index_path
    stats: dict[str, int] | None = None
    try:
        stats = server.store.stats()
    except Exception:  # noqa: BLE001
        pass
    checks.append(check_index(db, stats))

    checks.extend(check_models())
    checks.extend(check_engine_tools())

    es = server.embedder.status()
    if not es["enabled"]:
        checks.extend(check_embeddings(False))
    else:
        health = es.get("engine_health")
        if not isinstance(health, dict):
            probe = EngineClient().health(timeout=2.0)
            if isinstance(probe, dict):
                health = probe
        checks.extend(
            check_embeddings(
                True,
                health if isinstance(health, dict) else None,
                es.get("last_error") if not isinstance(health, dict) else None,
                int(es["embedded"]),
                int(es["total"]),
                bool(es["sidecar_exists"]),
                str(es["sidecar_path"]),
                int(es["sidecar_size"]),
            )
        )

    checks.extend(check_runtime_state())

    summary = summarize(checks)
    header = (
        f"rag_doctor: {summary['verdict']} · "
        f"{summary['ok']} OK · {summary['warn']} WARN · {summary['fail']} FAIL"
    )
    return "\n".join([header] + [format_check(c) for c in checks])
