# -*- coding: utf-8 -*-
"""Pure (no tkinter) collection logic for NPU-RAG Monitor.

Stdlib only. Read-only with respect to the engine and index: it only reads
GET /health, engine.log, index.sqlite/vectors.bin, the shared rag_doctor
checks and process metadata. The Tk/Win32 tray UI lives in
``tools/opencode_monitor.pyw``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import queue
import re
import sqlite3
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

if sys.platform == "win32":
    import ctypes
    import ctypes.wintypes as wt
else:  # pragma: no cover
    ctypes = None
    wt = None

REPO_ROOT = Path(__file__).resolve().parents[1]

_SERVER_DIR = REPO_ROOT / "server"
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))
try:  # reuse read-only checks from rag_doctor/cleanup (stdlib-only)
    from npu_rag_mcp import cleanup as rag_cleanup
    from npu_rag_mcp import config as rag_config
    from npu_rag_mcp import doctor as rag_doctor
    from npu_rag_mcp import usage as rag_usage
except Exception:  # pragma: no cover - monitor degrades gracefully
    rag_cleanup = None
    rag_config = None
    rag_doctor = None
    rag_usage = None


# ---------------------------------------------------------------------------
# Paths / formatting / small helpers
# ---------------------------------------------------------------------------

def data_home() -> Path:
    raw = os.environ.get("NPU_RAG_HOME")
    if raw:
        return Path(raw).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "npu-rag"
    return Path.home() / ".local" / "share" / "npu-rag"


def engine_url() -> str:
    return os.environ.get("NPU_RAG_ENGINE_URL", "http://127.0.0.1:17653").rstrip("/")


def workspace_key(root: Path) -> str:
    return hashlib.sha1(os.path.normcase(str(root)).encode("utf-8")).hexdigest()[:16]


def fmt_bytes(n: float | int | None) -> str:
    if n is None:
        return "—"
    n = float(n)
    if n < 1024:
        return f"{int(n)} Б"
    for unit in ("КБ", "МБ", "ГБ", "ТБ"):
        n /= 1024.0
        if n < 1024 or unit == "ТБ":
            return f"{n:.1f} {unit}" if n < 100 else f"{n:.0f} {unit}"
    return f"{n:.1f} ТБ"


def fmt_tokens(n: float | int | None) -> str:
    if n is None:
        return "—"
    try:
        v = float(n)
    except (TypeError, ValueError):
        return "—"
    if abs(v) < 1000:
        return f"{v:.0f}"
    if abs(v) < 1_000_000:
        return f"{v / 1000.0:.1f} тыс."
    return f"{v / 1_000_000.0:.2f} млн"


def empty_usage_stats() -> dict:
    return {
        "calls": 0,
        "searches": 0,
        "unique_files": 0,
        "mcp_chars": 0,
        "baseline_chars": 0,
        "low_baseline_chars": 0,
        "mcp_tokens": 0,
        "baseline_tokens": 0,
        "low_baseline_tokens": 0,
        "saved_tokens": 0,
        "saved_pct": None,
        "low_saved_tokens": 0,
        "low_saved_pct": None,
        "legacy_calls": 0,
        "since": None,
        "last": None,
        "tools": {},
    }


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "—"
    if ms < 1000:
        return f"{ms:.0f} мс" if ms >= 10 else f"{ms:.1f} мс"
    return f"{ms / 1000.0:.2f} с"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "—"
    s = int(seconds)
    if s < 60:
        return f"{s} с"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} мин {s:02d} с"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h} ч {m:02d} мин"
    d, h = divmod(h, 24)
    return f"{d} д {h} ч"


def fmt_ts(ts: float | None, with_date: bool = True) -> str:
    if not ts:
        return "—"
    try:
        dt = datetime.fromtimestamp(ts)
    except (OverflowError, OSError, ValueError):
        return "—"
    return dt.strftime("%d.%m %H:%M:%S" if with_date else "%H:%M:%S")


def fmt_clock(ts: float | None) -> str:
    if not ts:
        return "журнал"
    return fmt_ts(ts, with_date=False)


def clip_middle(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    if max_len < 8:
        return text[:max_len]
    left = (max_len - 1) // 2
    right = max_len - 1 - left
    return text[:left] + "…" + text[-right:]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        value = default
    return max(lo, min(hi, value))


_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def sparkline(values, width: int = 12) -> str:
    """Compact unicode sparkline for the last `width` samples."""
    data = [float(v) for v in values if v is not None]
    if not data:
        return "—"
    data = data[-width:]
    lo, hi = min(data), max(data)
    if hi - lo < 1e-9:
        return _SPARK_BLOCKS[3] * len(data)
    span = hi - lo
    return "".join(
        _SPARK_BLOCKS[int(round((v - lo) / span * 7))] for v in data
    )


def percentile(values, pct: float) -> float | None:
    """Nearest-rank percentile (pct in 0..100)."""
    data = sorted(float(v) for v in values if v is not None)
    if not data:
        return None
    if len(data) == 1:
        return data[0]
    rank = max(1, min(len(data), math.ceil(pct / 100.0 * len(data))))
    return data[rank - 1]


# Expected model configuration (same aliases/defaults as server/npu_rag_mcp/config.py).
_EMBED_MODEL_INFO = {
    "qwen3-embedding-0.6b": ("Qwen3-Embedding-0.6B", 1024),
    "e5-small": ("multilingual-e5-small", 384),
}
_EMBED_MODEL_ALIASES = {
    "qwen3": "qwen3-embedding-0.6b",
    "qwen3-embedding-0.6b": "qwen3-embedding-0.6b",
    "qwen3-embedding-0.6b-1024": "qwen3-embedding-0.6b",
    "e5": "e5-small",
    "e5-small": "e5-small",
    "multilingual-e5-small": "e5-small",
}
_RERANK_MODEL_NAMES = {
    "qwen3-reranker-0.6b": "Qwen3-Reranker-0.6B",
    "qwen3-reranker": "Qwen3-Reranker-0.6B",
    "qwen3reranker": "Qwen3-Reranker-0.6B",
}


def detect_projects_root(workspace: Path) -> Path | None:
    """Find the JetBrains projects folder containing `workspace` (e.g. IdeaProjects)."""
    try:
        ws = workspace.resolve()
    except OSError:
        ws = workspace
    for parent in (ws, *ws.parents):
        if parent.name.casefold() == "ideaprojects":
            return parent if parent.is_dir() else None
    return None


def expected_models() -> dict:
    """Models/options expected by the MCP layer from environment variables."""
    raw_embed = os.environ.get(
        "NPU_RAG_EMBED_MODEL", "qwen3-embedding-0.6b"
    ).strip()
    key = _EMBED_MODEL_ALIASES.get(raw_embed.lower()) or _EMBED_MODEL_ALIASES.get(raw_embed)
    if key:
        embed_name, embed_dim = _EMBED_MODEL_INFO[key]
    else:
        embed_name, embed_dim = (raw_embed or "Qwen3-Embedding-0.6B"), None
    raw_rr = os.environ.get(
        "NPU_RAG_RERANK_MODEL", "qwen3-reranker-0.6b"
    ).strip()
    rr_name = (
        _RERANK_MODEL_NAMES.get(raw_rr.lower())
        or _RERANK_MODEL_NAMES.get(raw_rr)
        or raw_rr
        or "Qwen3-Reranker-0.6B"
    )
    return {
        "embed_name": embed_name,
        "embed_dim": embed_dim,
        "rerank_enabled": _env_bool("NPU_RAG_RERANK", True),
        "rerank_name": rr_name,
        "embed_enabled": _env_bool("NPU_RAG_EMBED", True),
        "cache_enabled": _env_bool("NPU_RAG_RERANK_CACHE", True),
        "cache_max": _env_int("NPU_RAG_RERANK_CACHE_MAX", 10000, 100, 1_000_000),
    }


def npuignore_info(workspace: Path) -> dict:
    """Read-only summary of `.npuignore` (active rules + mtime)."""
    path = Path(workspace) / ".npuignore"
    info = {
        "present": False,
        "path": str(path),
        "rules": 0,
        "mtime": None,
        "stale": False,
        "error": None,
    }
    try:
        st = path.stat()
    except OSError:
        return info
    if not path.is_file():
        return info
    info["present"] = True
    info["mtime"] = st.st_mtime
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info
    rules = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        rules += 1
    info["rules"] = rules
    return info


# ---------------------------------------------------------------------------
# Windows process sampling (ctypes, no external packages)
# ---------------------------------------------------------------------------

if sys.platform == "win32":
    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wt.DWORD),
            ("cntUsage", wt.DWORD),
            ("th32ProcessID", wt.DWORD),
            ("th32DefaultHeapID", ctypes.c_void_p),
            ("th32ModuleID", wt.DWORD),
            ("cntThreads", wt.DWORD),
            ("th32ParentProcessID", wt.DWORD),
            ("pcPriClassBase", wt.LONG),
            ("dwFlags", wt.DWORD),
            ("szExeFile", wt.WCHAR * 260),
        ]

    class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
        _fields_ = [
            ("cb", wt.DWORD),
            ("PageFaultCount", wt.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
            ("PrivateUsage", ctypes.c_size_t),
        ]

    class UNICODE_STRING(ctypes.Structure):
        _fields_ = [
            ("Length", wt.USHORT),
            ("MaximumLength", wt.USHORT),
            ("Buffer", wt.LPWSTR),
        ]


class ProcessSampler:
    """Enumerates npu-encoder / npu-rag MCP processes and their memory/CPU."""

    _CANDIDATE_EXES = {"python.exe", "pythonw.exe", "npu-encoder.exe"}

    def __init__(self) -> None:
        self._prev: dict[int, tuple[int, float]] = {}
        self._ok = False
        if sys.platform == "win32":
            try:
                k32 = ctypes.windll.kernel32
                nt = ctypes.windll.ntdll
                psapi = ctypes.windll.psapi
                k32.CreateToolhelp32Snapshot.argtypes = [wt.DWORD, wt.DWORD]
                k32.CreateToolhelp32Snapshot.restype = wt.HANDLE
                k32.Process32FirstW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
                k32.Process32FirstW.restype = wt.BOOL
                k32.Process32NextW.argtypes = [wt.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
                k32.Process32NextW.restype = wt.BOOL
                k32.CloseHandle.argtypes = [wt.HANDLE]
                k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
                k32.OpenProcess.restype = wt.HANDLE
                k32.GetProcessTimes.argtypes = [
                    wt.HANDLE,
                    ctypes.POINTER(wt.FILETIME),
                    ctypes.POINTER(wt.FILETIME),
                    ctypes.POINTER(wt.FILETIME),
                    ctypes.POINTER(wt.FILETIME),
                ]
                k32.GetProcessTimes.restype = wt.BOOL
                psapi.GetProcessMemoryInfo.argtypes = [
                    wt.HANDLE,
                    ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX),
                    wt.DWORD,
                ]
                psapi.GetProcessMemoryInfo.restype = wt.BOOL
                nt.NtQueryInformationProcess.argtypes = [
                    wt.HANDLE,
                    wt.ULONG,
                    ctypes.c_void_p,
                    wt.ULONG,
                    ctypes.POINTER(wt.ULONG),
                ]
                nt.NtQueryInformationProcess.restype = wt.LONG
                self._k32, self._nt, self._psapi = k32, nt, psapi
                self._ok = True
            except Exception:
                self._ok = False

    def _get_cmdline(self, handle) -> str:
        size = 2048
        buf = ctypes.create_string_buffer(size)
        retlen = wt.ULONG(0)
        status = self._nt.NtQueryInformationProcess(handle, 60, buf, size, ctypes.byref(retlen))
        if status != 0 and retlen.value > size:
            size = int(retlen.value) + 32
            buf = ctypes.create_string_buffer(size)
            status = self._nt.NtQueryInformationProcess(handle, 60, buf, size, ctypes.byref(retlen))
        if status != 0:
            return ""
        try:
            us = UNICODE_STRING.from_buffer(buf)
            return ctypes.wstring_at(us.Buffer, us.Length // 2)
        except Exception:
            return ""

    @staticmethod
    def _filetime_epoch(ft) -> float:
        ticks = (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)
        return ticks / 10_000_000.0 - 11644473600.0

    @staticmethod
    def _filetime_u100(ft) -> int:
        return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)

    def sample(self, health_pid: int | None = None) -> tuple[list[dict], dict | None]:
        """Returns (relevant processes, engine process or None)."""
        if not self._ok:
            return [], None
        now = time.time()
        found: list[dict] = []
        seen_pids: set[int] = set()
        snap = self._k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return [], None
        try:
            pe = PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            ok = self._k32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                pid = int(pe.th32ProcessID)
                name = str(pe.szExeFile)
                low = name.lower()
                if pid and (low in self._CANDIDATE_EXES or (health_pid and pid == health_pid)):
                    seen_pids.add(pid)
                    h = self._k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                    if h:
                        try:
                            cmd = self._get_cmdline(h)
                            cmdlow = cmd.lower()
                            role = None
                            if low == "npu-encoder.exe" or (health_pid and pid == health_pid):
                                role = "engine"
                            elif "npu_rag_mcp" in cmdlow or "npu-rag-mcp" in cmdlow:
                                role = "mcp"
                            elif "tokenizer_helper.py" in cmdlow:
                                role = "helper"
                            if role is not None:
                                pmc = PROCESS_MEMORY_COUNTERS_EX()
                                pmc.cb = ctypes.sizeof(pmc)
                                mem_ok = self._psapi.GetProcessMemoryInfo(
                                    h, ctypes.byref(pmc), pmc.cb
                                )
                                c_time, e_time, k_time, u_time = (wt.FILETIME(), wt.FILETIME(),
                                                                  wt.FILETIME(), wt.FILETIME())
                                times_ok = self._k32.GetProcessTimes(
                                    h, ctypes.byref(c_time), ctypes.byref(e_time),
                                    ctypes.byref(k_time), ctypes.byref(u_time)
                                )
                                created = self._filetime_epoch(c_time) if times_ok else None
                                total_u100 = (
                                    self._filetime_u100(k_time) + self._filetime_u100(u_time)
                                    if times_ok else 0
                                )
                                cpu_pct = None
                                if times_ok and pid in self._prev:
                                    prev_u100, prev_t = self._prev[pid]
                                    dt = now - prev_t
                                    if dt > 0.05:
                                        cpu_pct = max(0.0, (total_u100 - prev_u100) / 1e7 / dt * 100.0)
                                if times_ok:
                                    self._prev[pid] = (total_u100, now)
                                mem_mb = pmc.WorkingSetSize / 1048576.0 if mem_ok else 0.0
                                priv_mb = pmc.PrivateUsage / 1048576.0 if mem_ok else 0.0
                                found.append({
                                    "pid": pid,
                                    "ppid": int(pe.th32ParentProcessID),
                                    "name": name,
                                    "role": role,
                                    "mem_mb": round(mem_mb, 1),
                                    "private_mb": round(priv_mb, 1),
                                    "cpu_pct": cpu_pct,
                                    "created": created,
                                    "uptime": max(0.0, now - created) if created else None,
                                    "cmd": cmd,
                                })
                        finally:
                            self._k32.CloseHandle(h)
                ok = self._k32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            self._k32.CloseHandle(snap)
        # Drop stale CPU baselines.
        self._prev = {pid: val for pid, val in self._prev.items() if pid in seen_pids}
        engine = None
        if health_pid:
            for p in found:
                if p["pid"] == health_pid:
                    engine = p
                    break
        if engine is None:
            for p in found:
                if p["role"] == "engine":
                    engine = p
                    break
        return found, engine


# ---------------------------------------------------------------------------
# Engine HTTP /health (read-only; never starts engine or NPU work)
# ---------------------------------------------------------------------------

class HealthChecker:
    def __init__(self, base_url: str, timeout: float = 0.4) -> None:
        self.base_url = base_url
        self.timeout = timeout

    def check(self) -> dict:
        url = self.base_url + "/health"
        started = time.perf_counter()
        req = urllib.request.Request(url, headers={"Connection": "close", "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read(65536)
                status = getattr(resp, "status", 200)
            data = json.loads(raw.decode("utf-8", errors="replace"))
            if not isinstance(data, dict) or not data.get("ok"):
                return {"online": False, "timeout": False, "error": "некорректный /health", "data": None}
            return {
                "online": True,
                "timeout": False,
                "error": None,
                "data": data,
                "latency_ms": (time.perf_counter() - started) * 1000.0,
            }
        except Exception as exc:  # noqa: BLE001
            reason = getattr(exc, "reason", exc)
            text = str(reason)
            is_timeout = "timed out" in text.lower() or "timeout" in text.lower()
            return {"online": False, "timeout": is_timeout, "error": text, "data": None}


# ---------------------------------------------------------------------------
# engine.log parser (requests, latencies, lifecycle events)
# ---------------------------------------------------------------------------

_RE_REQ = re.compile(
    r"^\[req\]\s+(\w+)\s+(\S+)(?:\s+count=(\d+))?\s+->\s+(\d+)\s+\(([^)]*)\)"
)
_RE_MS = re.compile(r"([\d.]+)\s*ms\b")
_RE_NPU_MS = re.compile(r"\bnpu\s+([\d.]+)\s*ms\b")
_RE_LOADED_MS = re.compile(r"loaded in\s+([\d.]+)\s+ms")
_RE_LOADED_RR_MS = re.compile(r"loaded reranker in\s+([\d.]+)\s+ms")
_RE_MODEL_NAME = re.compile(r'"model"\s*:\s*"([^"]+)"')


class EngineLogMonitor:
    MAX_READ = 4 * 1024 * 1024

    def __init__(self, path: Path) -> None:
        self.path = path
        self.ident: tuple[int, int] | None = None
        self.offset = 0
        self.pending = b""
        self.stats: dict[str, dict] = {}
        self.samples: dict[str, deque[float]] = {}
        self.last_request: dict | None = None
        self.last_event: dict | None = None
        self._reset_stats()

    @staticmethod
    def _empty_kind() -> dict:
        return {
            "requests": 0, "errors": 0, "items": 0,
            "total_ms": 0.0, "ms_count": 0,
            "total_npu_ms": 0.0, "npu_count": 0,
            "last_ms": None, "last_npu_ms": None, "last_count": 0,
            "last_status": None, "last_at": None,
        }

    def _reset_stats(self) -> None:
        self.stats = {
            "search": self._empty_kind(),
            "embed": self._empty_kind(),
            "rerank": self._empty_kind(),
        }
        self.samples = {k: deque(maxlen=512) for k in self.stats}
        self.last_request = None
        self.last_event = None

    def _parse(self, line: str, live: bool) -> None:
        now = time.time()
        if line.startswith("[req]"):
            m = _RE_REQ.match(line)
            if not m:
                return
            _method, path, count_s, status_s, inside = m.groups()
            kind = path.strip("/").split("?", 1)[0]
            if kind == "health":
                return
            status = int(status_s)
            count = int(count_s) if count_s else 0
            ms_m = _RE_MS.search(inside)
            npu_m = _RE_NPU_MS.search(inside)
            ms = float(ms_m.group(1)) if ms_m else None
            npu_ms = float(npu_m.group(1)) if npu_m else None
            st = self.stats.get(kind)
            if st is not None:
                st["requests"] += 1
                if status >= 400:
                    st["errors"] += 1
                st["items"] += count
                if ms is not None:
                    st["total_ms"] += ms
                    st["ms_count"] += 1
                    series = self.samples.get(kind)
                    if series is not None:
                        series.append(ms)
                if npu_ms is not None:
                    st["total_npu_ms"] += npu_ms
                    st["npu_count"] += 1
                st["last_ms"] = ms
                st["last_npu_ms"] = npu_ms
                st["last_count"] = count
                st["last_status"] = status
                st["last_at"] = now if live else None
            self.last_request = {
                "kind": kind,
                "count": count,
                "status": status,
                "ms": ms,
                "npu_ms": npu_ms,
                "at": now if live else None,
            }
            return

        if not line.startswith("[npu-encoder]"):
            return
        body = line[len("[npu-encoder]"):].strip()
        event = None
        is_err = False
        if body.startswith("loading model"):
            event = "загрузка моделей..."
        elif body.startswith("loaded reranker in "):
            m = _RE_LOADED_RR_MS.search(body)
            model_m = _RE_MODEL_NAME.search(body)
            model = model_m.group(1) if model_m else "Reranker"
            if m:
                event = f"{model} загружен за {float(m.group(1)):.0f} мс"
        elif body.startswith("loaded in "):
            m = _RE_LOADED_MS.search(body)
            model_m = _RE_MODEL_NAME.search(body)
            model = model_m.group(1) if model_m else "Embedding"
            if m:
                event = f"{model} загружен за {float(m.group(1)):.0f} мс"
        elif body.startswith("listening on "):
            event = "движок слушает " + body[len("listening on "):].strip()
        elif body.startswith("FAILED"):
            event = body[:160]
            is_err = True
        elif body.startswith("NPU contexts"):
            event = body
        if event:
            self.last_event = {"text": event, "at": now if live else None, "error": is_err}

    def poll(self) -> bool:
        try:
            st = self.path.stat()
        except OSError:
            if self.ident is not None:
                self.ident = None
                self.offset = 0
                self.pending = b""
                self._reset_stats()
            return False
        ident = (int(st.st_dev), int(st.st_ino))
        reset = ident != self.ident or st.st_size < self.offset
        if reset:
            self._reset_stats()
            self.offset = 0
            self.pending = b""
            self.ident = ident
        if not reset and st.st_size == self.offset:
            return False
        try:
            with self.path.open("rb") as f:
                if reset and st.st_size > self.MAX_READ:
                    f.seek(st.st_size - self.MAX_READ)
                    skip_partial = True
                else:
                    f.seek(self.offset)
                    skip_partial = False
                data = f.read()
                self.offset = f.tell()
        except OSError:
            return False
        live = not reset
        if skip_partial and data:
            nl = data.find(b"\n")
            data = data[nl + 1:] if nl >= 0 else b""
        self.pending += data
        lines = self.pending.split(b"\n")
        self.pending = lines.pop()
        for raw in lines:
            text = raw.decode("utf-8", errors="replace").rstrip("\r")
            if text:
                self._parse(text, live)
        return True

    def snapshot(self) -> dict:
        stats: dict[str, dict] = {}
        for kind, values in self.stats.items():
            item = dict(values)
            series = self.samples.get(kind)
            data = list(series) if series is not None else []
            item["p50_ms"] = percentile(data, 50)
            item["p90_ms"] = percentile(data, 90)
            item["p99_ms"] = percentile(data, 99)
            item["recent_ms"] = data[-24:]
            stats[kind] = item
        return {
            "stats": stats,
            "last_request": dict(self.last_request) if self.last_request else None,
            "last_event": dict(self.last_event) if self.last_event else None,
        }


# ---------------------------------------------------------------------------
# Index statistics (read-only sqlite + vectors sidecar header)
# ---------------------------------------------------------------------------

class IndexMonitor:
    def __init__(
        self,
        workspace: Path,
        home: Path,
        refresh_seconds: float = 2.5,
        index_dir: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.index_dir = index_dir or (home / "indexes" / workspace_key(workspace))
        self.db_path = self.index_dir / "index.sqlite"
        self.vec_path = self.index_dir / "vectors.bin"
        self.refresh_seconds = refresh_seconds
        self._last_refresh = 0.0
        self._cache: dict | None = None

    @staticmethod
    def _read_vec_header(path: Path) -> tuple[int, int] | None:
        try:
            with path.open("rb") as f:
                head = f.read(32)
            if len(head) < 32:
                return None
            magic, _version, dim, count, _flags, _reserved = struct.unpack("<8sIIIIQ", head)
            if magic != b"NPUVEC1\x00":
                return None
            return int(dim), int(count)
        except OSError:
            return None

    def _collect(self) -> dict:
        info = {
            "present": False,
            "workspace": str(self.workspace),
            "index_dir": str(self.index_dir),
            "files": 0,
            "chunks": 0,
            "source_bytes": 0,
            "vectors": None,
            "vec_dim": None,
            "embed_model": "",
            "embed_dim": None,
            "rerank_cache": None,
            "rerank_cache_reused": None,
            "rerank_cache_max": expected_models()["cache_max"],
            "rerank_cache_enabled": expected_models()["cache_enabled"],
            "rerank_cache_last_hit": None,
            "db_bytes": 0,
            "vectors_bytes": 0,
            "sidecar_exists": False,
            "dir_bytes": 0,
            "updated_at": None,
            "scan_finished_at": None,
            "npuignore": npuignore_info(self.workspace),
            "empty": False,
            "rebuild_hint": False,
            "error": None,
        }
        if not self.db_path.exists():
            return info
        try:
            info["db_bytes"] = self.db_path.stat().st_size
        except OSError:
            pass
        try:
            uri = "file:" + self.db_path.resolve().as_posix() + "?mode=ro"
            con = sqlite3.connect(uri, uri=True, timeout=1.0)
            try:
                meta = {str(k): str(v) for k, v in con.execute("SELECT key, value FROM meta")}
                info["present"] = True
                info["files"] = int(con.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                info["chunks"] = int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
                info["source_bytes"] = int(
                    con.execute("SELECT COALESCE(SUM(size), 0) FROM files").fetchone()[0]
                )
                try:
                    row = con.execute(
                        "SELECT COUNT(*), "
                        "COALESCE(SUM(CASE WHEN last_used_at > created_at + 0.001 "
                        "THEN 1 ELSE 0 END), 0), "
                        "MAX(CASE WHEN last_used_at > created_at + 0.001 "
                        "THEN last_used_at END) "
                        "FROM rerank_cache"
                    ).fetchone()
                    info["rerank_cache"] = int(row[0] or 0)
                    info["rerank_cache_reused"] = int(row[1] or 0)
                    info["rerank_cache_last_hit"] = (
                        float(row[2]) if row[2] is not None else None
                    )
                except sqlite3.Error:
                    info["rerank_cache"] = None
            finally:
                con.close()
            info["embed_model"] = meta.get("embed_model", "")
            try:
                dim = int(meta.get("embed_dim", "") or 0)
                info["embed_dim"] = dim or None
            except ValueError:
                pass
            stamps = []
            for key in ("embed_updated_at", "last_scan_finished_at"):
                try:
                    val = float(meta.get(key, "") or 0)
                    if val > 0:
                        stamps.append(val)
                except ValueError:
                    pass
            if stamps:
                info["updated_at"] = max(stamps)
            try:
                scan_ts = float(meta.get("last_scan_finished_at", "") or 0)
                if scan_ts > 0:
                    info["scan_finished_at"] = scan_ts
            except ValueError:
                pass
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"{type(exc).__name__}: {exc}"
        if self.vec_path.exists():
            info["sidecar_exists"] = True
            try:
                info["vectors_bytes"] = self.vec_path.stat().st_size
            except OSError:
                pass
            hdr = self._read_vec_header(self.vec_path)
            if hdr:
                info["vec_dim"], info["vectors"] = hdr
        try:
            if self.index_dir.is_dir():
                info["dir_bytes"] = sum(
                    f.stat().st_size
                    for f in self.index_dir.rglob("*")
                    if f.is_file()
                )
        except OSError:
            pass
        ign = info["npuignore"]
        if ign.get("present") and not ign.get("error"):
            scan_ts = info.get("scan_finished_at")
            ign["stale"] = bool(
                scan_ts and ign.get("mtime")
                and float(ign["mtime"]) > float(scan_ts) + 0.001
            )
        empty = bool(info["present"]) and info["files"] == 0 and info["chunks"] == 0
        info["empty"] = empty
        info["rebuild_hint"] = bool(empty and info.get("scan_finished_at"))
        return info

    def get(self) -> dict:
        now = time.time()
        if self._cache is None or now - self._last_refresh >= self.refresh_seconds:
            self._cache = self._collect()
            self._last_refresh = now
        return self._cache


# ---------------------------------------------------------------------------
# Collector (background snapshot builder)
# ---------------------------------------------------------------------------

class Collector:
    def __init__(
        self,
        workspace: Path,
        interval: float = 1.0,
        projects_root: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.home = data_home()
        self.url = engine_url()
        self.interval = interval
        if projects_root is not None:
            self.projects_root: Path | None = Path(projects_root).expanduser().resolve()
        else:
            self.projects_root = detect_projects_root(workspace)
        self.proc_sampler = ProcessSampler()
        self.health = HealthChecker(self.url, timeout=0.4)
        self.log = EngineLogMonitor(self.home / "engine.log")
        self.index = IndexMonitor(workspace, self.home)
        initial_key = workspace_key(workspace)
        self._primary_key: str = initial_key
        self._selected_key: str = initial_key
        self._monitors: dict[str, IndexMonitor] = {initial_key: self.index}
        self._last_discovery = 0.0
        self._discovery_interval = 5.0
        self._health_result: dict = {"online": False, "timeout": False,
                                     "error": "ещё не проверялось", "data": None}
        self._last_good_health: dict | None = None
        self._next_health_at = 0.0
        self._health_every = max(1.5, interval * 2.0)
        self._tokenizer_cache: tuple[str, tuple[str, str], float] | None = None
        self._usage_cache: tuple[str, float, dict] | None = None

    @staticmethod
    def _read_index_workspace(db_path: Path) -> str | None:
        try:
            uri = "file:" + db_path.resolve().as_posix() + "?mode=ro"
            con = sqlite3.connect(uri, uri=True, timeout=1.0)
            try:
                row = con.execute(
                    "SELECT value FROM meta WHERE key='workspace'"
                ).fetchone()
            finally:
                con.close()
            return str(row[0]) if row and row[0] else None
        except Exception:  # noqa: BLE001
            return None

    def _discover_indexes(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_discovery < self._discovery_interval:
            return
        self._last_discovery = now
        # key -> (workspace path, explicit index dir or None for expected default)
        desired: dict[str, tuple[Path, Path | None]] = {}
        if self.projects_root is not None:
            try:
                for child in self.projects_root.iterdir():
                    if not child.is_dir() or child.name.startswith("."):
                        continue
                    try:
                        resolved = child.resolve()
                    except OSError:
                        resolved = child
                    desired[workspace_key(resolved)] = (resolved, None)
            except OSError:
                pass
        root = self.home / "indexes"
        try:
            children = list(root.iterdir()) if root.exists() else []
        except OSError:
            children = []
        for child in children:
            if not child.is_dir():
                continue
            db_path = child / "index.sqlite"
            if not db_path.exists():
                continue
            key = child.name
            if key in desired:
                desired[key] = (desired[key][0], child)
            else:
                ws_raw = self._read_index_workspace(db_path)
                ws_path = Path(ws_raw) if ws_raw else Path(child.name)
                try:
                    resolved_ws = ws_path.expanduser().resolve()
                except OSError:
                    resolved_ws = ws_path
                if resolved_ws == Path.home().resolve() or resolved_ws.parent == resolved_ws:
                    continue  # never list accidental home/drive-root indexes
                desired[key] = (ws_path, child)
        if self._selected_key not in desired:
            cur = self._monitors.get(self._selected_key)
            ws_path = cur.workspace if cur is not None else self.workspace
            desired[self._selected_key] = (ws_path, None)
        for key in list(self._monitors):
            if key not in desired:
                del self._monitors[key]
        for key, (ws_path, idx_dir) in desired.items():
            if key in self._monitors:
                continue
            index_dir = idx_dir or (self.home / "indexes" / key)
            self._monitors[key] = IndexMonitor(
                ws_path, self.home, refresh_seconds=5.0, index_dir=index_dir
            )

    def select_workspace(self, key: str) -> None:
        if key in self._monitors:
            self._selected_key = key
        else:
            # The key may have appeared in a snapshot just before re-discovery.
            self._discover_indexes(force=True)
            if key in self._monitors:
                self._selected_key = key

    def _build_workspaces(
        self,
        infos: dict[str, dict],
        exp: dict,
        orphan_keys: set[str] | None = None,
    ) -> list[dict]:
        names: dict[str, str] = {}
        for key, info in infos.items():
            ws = str(info.get("workspace") or key)
            p = Path(ws)
            names[key] = p.name or ws or key[:8]
        counts = Counter(names.values())
        for key, info in infos.items():
            if counts[names[key]] > 1:
                p = Path(str(info.get("workspace") or key))
                if p.parent.name:
                    names[key] = f"{p.parent.name}/{p.name}"
        counts = Counter(names.values())
        for key, info in infos.items():
            if counts[names[key]] > 1:
                names[key] = str(info.get("workspace") or key)
        items: list[dict] = []
        for key, info in infos.items():
            chunks = int(info.get("chunks") or 0)
            files = int(info.get("files") or 0)
            vectors = info.get("vectors")
            if vectors is None or chunks <= 0:
                coverage = None
            else:
                coverage = 100.0 * int(vectors) / chunks
            ws_raw = str(info.get("workspace") or "")
            try:
                ws_exists = bool(ws_raw) and Path(ws_raw).is_dir()
            except OSError:
                ws_exists = False
            if orphan_keys is not None:
                orphan = key in orphan_keys
            else:
                orphan = (
                    bool(info.get("present")) and not ws_exists
                    and key != self._primary_key
                )
            ign = info.get("npuignore") if isinstance(info.get("npuignore"), dict) else {}
            warn = False
            if info.get("present"):
                if info.get("error"):
                    warn = True
                if vectors is None and chunks > 0:
                    warn = True
                elif vectors is not None and chunks and int(vectors) < chunks:
                    warn = True
                model = str(info.get("embed_model") or "")
                if model and exp["embed_name"] and model != exp["embed_name"]:
                    warn = True
                dim = info.get("embed_dim") or info.get("vec_dim")
                if dim and exp["embed_dim"]:
                    try:
                        if int(dim) != int(exp["embed_dim"]):
                            warn = True
                    except (TypeError, ValueError):
                        pass
            present = bool(info.get("present"))
            empty = (
                bool(info.get("empty"))
                if "empty" in info
                else bool(present and files == 0 and chunks == 0)
            )
            if orphan or ign.get("stale") or empty:
                warn = True
            items.append({
                "key": key,
                "workspace": ws_raw,
                "name": names[key],
                "files": files,
                "chunks": chunks,
                "vectors": int(vectors) if vectors is not None else None,
                "coverage": coverage,
                "embed_model": str(info.get("embed_model") or ""),
                "embed_dim": info.get("vec_dim") or info.get("embed_dim"),
                "updated_at": info.get("updated_at"),
                "scan_finished_at": info.get("scan_finished_at"),
                "present": present,
                "orphan": orphan,
                "empty": empty,
                "index_bytes": int(info.get("dir_bytes") or 0),
                "npuignore": ign,
                "warn": warn,
                "selected": key == self._selected_key,
            })
        items.sort(key=lambda it: (it["name"].casefold(), it["workspace"].casefold()))
        return items

    @staticmethod
    def _orphan_rows(scan_orphans: list[dict], existing_keys: set[str]) -> list[dict]:
        """Rows for orphaned index dirs not represented in `infos` (e.g. no DB)."""
        rows: list[dict] = []
        for item in scan_orphans:
            key = str(item.get("key") or "")
            if not key or key in existing_keys:
                continue
            ws = str(item.get("workspace") or "")
            idx_path = str(item.get("path") or "")
            name = (Path(ws).name if ws else "") or key
            ign = npuignore_info(Path(ws)) if ws else {
                "present": False, "path": str(Path(ws) / ".npuignore") if ws else "",
                "rules": 0, "mtime": None, "stale": False, "error": None,
            }
            rows.append({
                "key": key,
                "workspace": ws or idx_path,
                "name": name,
                "files": 0,
                "chunks": 0,
                "vectors": None,
                "coverage": None,
                "embed_model": "",
                "embed_dim": None,
                "updated_at": None,
                "scan_finished_at": None,
                "present": False,
                "orphan": True,
                "empty": False,
                "index_bytes": int(item.get("bytes") or 0),
                "npuignore": ign,
                "warn": True,
                "selected": False,
            })
        return rows

    def _check_health(self, force: bool = False) -> dict:
        now = time.time()
        if force or now >= self._next_health_at:
            result = self.health.check()
            self._health_result = result
            if result.get("online"):
                self._last_good_health = {
                    "data": result["data"],
                    "at": time.time(),
                }
                self._next_health_at = time.time() + self._health_every
            else:
                # If a request is in progress, /health is queued behind it;
                # retry a bit sooner so the status returns to online promptly.
                delay = 1.1 if result.get("timeout") else 1.5
                self._next_health_at = time.time() + delay
        return self._health_result

    def request_health_soon(self) -> None:
        self._next_health_at = 0.0

    def _tokenizer_cached(self) -> tuple[str, str] | None:
        if rag_config is None or rag_doctor is None:
            return None
        try:
            py = Path(rag_config.tokenizer_python())
            if not py.is_file():
                return None
        except Exception:
            return None
        now = time.time()
        cache = self._tokenizer_cache
        if cache is not None and cache[0] == str(py) and now - cache[2] < 60.0:
            return cache[1]
        try:
            result = rag_doctor.check_tokenizers_import(py, timeout=5.0)
        except Exception:
            result = (rag_doctor.WARN, "cannot run tokenizer check")
        self._tokenizer_cache = (str(py), result, now)
        return result

    def _doctor_checks(
        self, health_data: dict | None, index_info: dict | None
    ) -> list[dict]:
        """Read-only checklist shared with `rag_doctor` (no RAGServer needed)."""
        if rag_config is None or rag_doctor is None:
            return []
        checks: list[dict] = []
        try:
            info = index_info if isinstance(index_info, dict) else {}
            ws = Path(str(info.get("workspace") or self.workspace))
            checks.append(rag_doctor.check_workspace(ws))
            index_dir = info.get("index_dir")
            db_path = (Path(str(index_dir)) / "index.sqlite") if index_dir else None
            stats = None
            if info.get("present"):
                stats = {
                    "files": int(info.get("files") or 0),
                    "chunks": int(info.get("chunks") or 0),
                }
            checks.append(rag_doctor.check_index(db_path, stats))
            checks.extend(rag_doctor.check_models())
            checks.extend(
                rag_doctor.check_engine_tools(tokenizer_result=self._tokenizer_cached())
            )
            try:
                enabled = bool(rag_config.embed_enabled())
            except Exception:
                enabled = True
            health = health_data if isinstance(health_data, dict) else None
            if enabled:
                chunks = int(info.get("chunks") or 0)
                vectors = info.get("vectors")
                sidecar_exists = bool(info.get("sidecar_exists"))
                sidecar_path = (
                    str(Path(str(index_dir)) / "vectors.bin") if index_dir else ""
                )
                sidecar_size = int(info.get("vectors_bytes") or 0)
                checks.extend(
                    rag_doctor.check_embeddings(
                        True,
                        health,
                        None,
                        int(vectors or 0),
                        chunks,
                        sidecar_exists,
                        sidecar_path,
                        sidecar_size,
                    )
                )
            else:
                checks.extend(rag_doctor.check_embeddings(False))
            checks.extend(rag_doctor.check_runtime_state())
        except Exception:
            return []
        return checks

    @staticmethod
    def _config_checks(
        health: dict | None,
        index_info: dict | None,
        state: str,
        orphan: bool = False,
        doctor_checks: list[dict] | None = None,
    ) -> dict:
        exp = expected_models()
        issues: list[str] = []
        checked = False
        doctor_info = None
        if doctor_checks:
            if rag_doctor is not None:
                try:
                    summary = rag_doctor.summarize(doctor_checks)
                except Exception:
                    summary = {"verdict": "WARN", "ok": 0, "warn": 0, "fail": 0}
            else:
                summary = {"verdict": "OK", "ok": len(doctor_checks), "warn": 0, "fail": 0}
            doctor_info = {"checks": doctor_checks, **summary}
        if isinstance(health, dict) and health:
            checked = True
            model = str(health.get("model") or "")
            if not exp["embed_enabled"]:
                issues.append("движок запущен, но NPU_RAG_EMBED=0")
            elif exp["embed_name"] and model and model != exp["embed_name"]:
                issues.append(
                    f"движок: {model}, ожидается {exp['embed_name']} "
                    "(NPU_RAG_EMBED_MODEL)"
                )
            exp_dim = exp["embed_dim"]
            hdim = health.get("dim")
            if exp_dim and hdim:
                try:
                    if int(hdim) != int(exp_dim):
                        issues.append(f"движок: dim {hdim}, ожидается {exp_dim}")
                except (TypeError, ValueError):
                    pass
            rr = health.get("reranker")
            rr_loaded = isinstance(rr, dict) and bool(rr.get("loaded"))
            if exp["rerank_enabled"]:
                if not rr_loaded:
                    issues.append("реранкер не загружен (NPU_RAG_RERANK=1)")
                else:
                    rr_model = str(rr.get("model") or "")
                    if rr_model and rr_model != exp["rerank_name"]:
                        issues.append(
                            f"реранкер: {rr_model}, ожидается {exp['rerank_name']} "
                            "(NPU_RAG_RERANK_MODEL)"
                        )
                    ctx = health.get("npu_contexts")
                    if ctx is None:
                        ctx = health.get("contexts")
                    if (health.get("arch") == "qwen3" and ctx is not None
                            and int(ctx) != 1):
                        issues.append(
                            f"контекстов NPU: {ctx}, ожидается 1 (общий для Qwen3)"
                        )
            elif rr_loaded:
                issues.append("реранкер загружен, но NPU_RAG_RERANK=0")
        if isinstance(index_info, dict) and not index_info.get("present"):
            if index_info.get("workspace"):
                checked = True
                err = index_info.get("error")
                if err:
                    issues.append(f"индекс: {err}")
                elif not doctor_checks:
                    issues.append(
                        f"индекс не найден — запустите rag_index для "
                        f"{Path(str(index_info.get('workspace'))).name or 'workspace'}"
                    )
        if isinstance(index_info, dict) and index_info.get("present"):
            checked = True
            im = str(index_info.get("embed_model") or "")
            if im and exp["embed_name"] and im != exp["embed_name"]:
                issues.append(
                    f"индекс: {im}, ожидается {exp['embed_name']} — нужен пересчёт"
                )
            idim = index_info.get("embed_dim") or index_info.get("vec_dim")
            if exp["embed_dim"] and idim:
                try:
                    if int(idim) != int(exp["embed_dim"]):
                        issues.append(
                            f"индекс: dim {idim}, ожидается {exp['embed_dim']}"
                        )
                except (TypeError, ValueError):
                    pass
            if orphan:
                issues.append(
                    "индекс осиротевший (workspace не найден) — "
                    "удалите: rag_cleanup confirm=true"
                )
            if not doctor_checks:
                chunks_n = int(index_info.get("chunks") or 0)
                vectors_n = index_info.get("vectors")
                if chunks_n > 0 and vectors_n is None:
                    issues.append(
                        f"индекс: нет vectors.bin при {chunks_n} чанках — "
                        "дождитесь бэкфилла или запустите rag_index (rebuild)"
                    )
                elif chunks_n > 0 and vectors_n is not None:
                    try:
                        if int(vectors_n) < chunks_n:
                            issues.append(
                                f"индекс: покрытие векторов {int(vectors_n)}/{chunks_n} — "
                                "бэкфилл не завершён"
                            )
                    except (TypeError, ValueError):
                        pass
            if index_info.get("empty") and not orphan:
                if index_info.get("rebuild_hint"):
                    issues.append(
                        "индекс пуст после сброса — идёт rebuild/скан; "
                        "проверьте rag_status"
                    )
                else:
                    issues.append(
                        "индекс пуст — идёт первичный скан или нечего индексировать"
                    )
            ign = index_info.get("npuignore")
            if isinstance(ign, dict) and ign.get("present"):
                if ign.get("error"):
                    issues.append(f".npuignore: ошибка чтения ({ign['error']})")
                elif ign.get("stale"):
                    issues.append(
                        ".npuignore изменён после индексации — запустите "
                        "rag_index (force), чтобы убрать игнорируемые файлы из индекса"
                    )
        if state in ("busy", "starting") and not health:
            checked = False
        return {
            "checked": checked,
            "issues": issues,
            "expected": exp,
            "doctor": doctor_info,
        }

    def _usage_stats(self, key: str) -> dict:
        now = time.time()
        cache = self._usage_cache
        if cache is not None and cache[0] == key and now - cache[1] < 5.0:
            return cache[2]
        stats: dict | None = None
        if rag_usage is not None:
            try:
                stats = rag_usage.aggregate_usage(
                    path=self.home / rag_usage.USAGE_FILENAME,
                    ws_key=key,
                )
            except Exception:  # noqa: BLE001 - monitor must still render
                stats = None
        if not isinstance(stats, dict):
            stats = empty_usage_stats()
        self._usage_cache = (key, now, stats)
        return stats

    def collect(self, force_health: bool = False) -> dict:
        ts = time.time()
        hres = self._check_health(force=force_health)
        online = bool(hres.get("online"))
        health_data = hres.get("data") if online else None
        health_pid = None
        if isinstance(health_data, dict):
            try:
                health_pid = int(health_data.get("pid") or 0) or None
            except (TypeError, ValueError):
                health_pid = None
        procs, engine_proc = self.proc_sampler.sample(health_pid)
        if (not online and engine_proc is not None
                and self._last_good_health is not None
                and isinstance(self._last_good_health.get("data"), dict)
                and self._last_good_health["data"].get("pid") == engine_proc.get("pid")):
            # Busy/starting process: reuse recent health details only if the PID matches.
            if ts - self._last_good_health.get("at", 0) <= 60:
                health_data = self._last_good_health["data"]

        if online:
            state = "online"
        elif engine_proc is not None:
            state = "busy" if hres.get("timeout") else "starting"
        else:
            state = "offline"
            self._last_good_health = None

        try:
            self.log.poll()
        except Exception:
            pass
        try:
            self._discover_indexes()
        except Exception:
            pass
        exp = expected_models()
        infos: dict[str, dict] = {}
        for key, mon in list(self._monitors.items()):
            mon.refresh_seconds = 2.5 if key == self._selected_key else 5.0
            try:
                infos[key] = mon.get()
            except Exception as exc:  # noqa: BLE001
                infos[key] = {
                    "present": False,
                    "workspace": str(mon.workspace),
                    "error": f"{type(exc).__name__}: {exc}",
                }
        selected_mon = self._monitors.get(self._selected_key)
        if selected_mon is None:
            selected_mon = IndexMonitor(self.workspace, self.home)
            self._monitors[self._selected_key] = selected_mon
            infos[self._selected_key] = selected_mon.get()
        self.index = selected_mon
        index_info = infos.get(self._selected_key) or selected_mon.get()
        scan: dict | None = None
        if rag_cleanup is not None:
            try:
                scan = rag_cleanup.scan_orphans(self.home / "indexes", self._primary_key)
            except Exception:  # noqa: BLE001 - monitor must still render
                scan = None
        orphan_list = list(scan.get("orphans") or []) if scan else None
        orphan_keys = (
            {str(it.get("key")) for it in orphan_list if it.get("key")}
            if orphan_list is not None
            else None
        )
        workspaces = self._build_workspaces(infos, exp, orphan_keys=orphan_keys)
        if orphan_list:
            workspaces.extend(
                self._orphan_rows(orphan_list, {it["key"] for it in workspaces})
            )
            workspaces.sort(
                key=lambda it: (it["name"].casefold(), str(it["workspace"]).casefold())
            )

        mcp_procs = [p for p in procs if p.get("role") in ("mcp", "helper")]
        mcp_mem = sum(float(p.get("mem_mb") or 0.0) for p in mcp_procs)
        mcp_cpus = [float(p["cpu_pct"]) for p in mcp_procs if p.get("cpu_pct") is not None]
        mcp_cpu = sum(mcp_cpus) if mcp_cpus else None
        engine_mem = float(engine_proc.get("mem_mb") or 0.0) if engine_proc else 0.0
        engine_cpu = engine_proc.get("cpu_pct") if engine_proc else None
        total_cpu_vals = list(mcp_cpus)
        if engine_cpu is not None:
            total_cpu_vals.append(float(engine_cpu))
        total_cpu = sum(total_cpu_vals) if total_cpu_vals else None

        log_info = self.log.snapshot()
        selected_item = next(
            (it for it in workspaces if it.get("key") == self._selected_key), None
        )
        orphan_selected = bool(selected_item.get("orphan")) if selected_item else False
        if scan is not None:
            cleanup = {
                "count": int(scan.get("count") or 0),
                "bytes": int(scan.get("bytes") or 0),
                "indexes": [
                    {
                        "key": str(it.get("key") or ""),
                        "name": (Path(str(it.get("workspace") or "")).name
                                 if it.get("workspace") else str(it.get("key") or "")),
                        "workspace": str(it.get("workspace") or ""),
                        "path": str(it.get("path") or ""),
                        "bytes": int(it.get("bytes") or 0),
                    }
                    for it in (scan.get("orphans") or [])
                ],
            }
        else:
            orphan_items = [it for it in workspaces if it.get("orphan")]
            cleanup = {
                "count": len(orphan_items),
                "bytes": sum(int(it.get("index_bytes") or 0) for it in orphan_items),
                "indexes": [
                    {
                        "key": it["key"],
                        "name": it.get("name"),
                        "workspace": it.get("workspace"),
                        "bytes": int(it.get("index_bytes") or 0),
                    }
                    for it in orphan_items
                ],
            }
        doctor_checks = self._doctor_checks(health_data, index_info)
        checks = self._config_checks(
            health_data,
            index_info,
            state,
            orphan=orphan_selected,
            doctor_checks=doctor_checks,
        )
        usage_stats = self._usage_stats(self._selected_key)
        return {
            "ts": time.time(),
            "state": state,
            "checks": checks,
            "state_error": hres.get("error"),
            "health_latency_ms": hres.get("latency_ms"),
            "health": health_data,
            "engine_proc": engine_proc,
            "mcp_count": len(mcp_procs),
            "mcp_mem_mb": round(mcp_mem, 1),
            "mcp_cpu_pct": mcp_cpu,
            "total_mem_mb": round(engine_mem + mcp_mem, 1),
            "total_cpu_pct": total_cpu,
            "index": index_info,
            "workspaces": workspaces,
            "cleanup": cleanup,
            "selected_workspace": str(index_info.get("workspace") or self.workspace),
            "log": log_info,
            "usage": usage_stats,
            "url": self.url,
            "workspace": str(self.workspace),
        }


class CollectorThread(threading.Thread):
    def __init__(
        self,
        collector: Collector,
        interval: float,
        out_q: queue.Queue,
        history: "HistoryStore | None" = None,
    ) -> None:
        super().__init__(name="npu-rag-collector", daemon=True)
        self.collector = collector
        self.interval = max(0.25, interval)
        self.out_q = out_q
        self.history = history
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._paused = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def refresh(self) -> None:
        self.collector.request_health_soon()
        self._wake.set()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()
            self._wake.set()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def run(self) -> None:
        while not self._stop.is_set():
            if self._paused.is_set():
                self._wake.wait(0.5)
                self._wake.clear()
                continue
            started = time.perf_counter()
            try:
                snap = self.collector.collect()
            except Exception as exc:  # noqa: BLE001
                snap = {
                    "ts": time.time(),
                    "state": "error",
                    "state_error": f"{type(exc).__name__}: {exc}",
                    "checks": {"checked": False, "issues": [], "expected": expected_models()},
                    "health": None,
                    "health_latency_ms": None,
                    "engine_proc": None,
                    "mcp_count": 0,
                    "mcp_mem_mb": 0.0,
                    "mcp_cpu_pct": None,
                    "total_mem_mb": 0.0,
                    "total_cpu_pct": None,
                    "index": {"present": False},
                    "workspaces": [],
                    "cleanup": {"count": 0, "bytes": 0, "indexes": []},
                    "selected_workspace": str(self.collector.workspace),
                    "log": {"stats": {}, "last_request": None, "last_event": None},
                    "usage": empty_usage_stats(),
                    "url": self.collector.url,
                    "workspace": str(self.collector.workspace),
                }
            if self.history is not None:
                try:
                    self.history.record(snap)
                except Exception:  # noqa: BLE001 - history must never break sampling
                    pass
            try:
                self.out_q.put_nowait(snap)
            except queue.Full:
                try:
                    self.out_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.out_q.put_nowait(snap)
                except queue.Full:
                    pass
            elapsed = time.perf_counter() - started
            wait = self.interval - elapsed
            if wait > 0:
                self._wake.wait(wait)
            self._wake.clear()


# ---------------------------------------------------------------------------
# Monitor history (compact JSONL ring) and alerts (edge-triggered rules)
# ---------------------------------------------------------------------------

def sample_from_snapshot(snap: dict) -> dict:
    """Compact history sample derived from a full Collector snapshot."""
    idx = snap.get("index") if isinstance(snap.get("index"), dict) else {}
    log = snap.get("log") if isinstance(snap.get("log"), dict) else {}
    stats = log.get("stats") if isinstance(log.get("stats"), dict) else {}
    requests = 0
    errors = 0
    search = {}
    for kind, st in stats.items():
        if not isinstance(st, dict):
            continue
        requests += int(st.get("requests") or 0)
        errors += int(st.get("errors") or 0)
        if kind == "search":
            search = st
    chunks = int(idx.get("chunks") or 0)
    vectors = idx.get("vectors")
    coverage = (
        round(100.0 * int(vectors) / chunks, 1)
        if vectors is not None and chunks > 0
        else None
    )
    cleanup = snap.get("cleanup") if isinstance(snap.get("cleanup"), dict) else {}
    workspaces = snap.get("workspaces") if isinstance(snap.get("workspaces"), list) else []
    stale_ignore = any(
        isinstance(it.get("npuignore"), dict) and it["npuignore"].get("stale")
        for it in workspaces
        if isinstance(it, dict)
    )
    empty_n = sum(
        1 for it in workspaces if isinstance(it, dict) and it.get("empty")
    )
    state = str(snap.get("state") or "offline")
    return {
        "ts": float(snap.get("ts") or time.time()),
        "state": state,
        "online": state == "online",
        "files": int(idx.get("files") or 0),
        "chunks": chunks,
        "vectors": int(vectors) if vectors is not None else None,
        "coverage": coverage,
        "requests": requests,
        "errors": errors,
        "search_ms": search.get("last_ms"),
        "search_p50": search.get("p50_ms"),
        "orphans": int(cleanup.get("count") or 0),
        "orphan_bytes": int(cleanup.get("bytes") or 0),
        "empty": empty_n,
        "stale_ignore": bool(stale_ignore),
        "mcp_mem_mb": float(snap.get("mcp_mem_mb") or 0.0),
        "total_mem_mb": float(snap.get("total_mem_mb") or 0.0),
    }


def history_path() -> Path:
    raw = os.environ.get("NPU_RAG_MONITOR_HISTORY")
    if raw:
        return Path(raw).expanduser()
    return data_home() / "monitor_history.jsonl"


class HistoryStore:
    """Append-only JSONL history with a bounded line count and write throttle."""

    def __init__(
        self,
        path: Path | None = None,
        max_lines: int = 5000,
        min_interval: float = 5.0,
    ) -> None:
        self.path = Path(path) if path is not None else history_path()
        self.max_lines = max(2, int(max_lines))
        self.min_interval = max(0.0, float(min_interval))
        self._last_write = 0.0
        self._count: int | None = None

    def _line_count(self) -> int:
        if self._count is None:
            try:
                with self.path.open("rb") as fh:
                    self._count = sum(1 for _ in fh)
            except OSError:
                self._count = 0
        return self._count

    def record(self, snap: dict, now: float | None = None, force: bool = False) -> bool:
        ts = time.time() if now is None else float(now)
        if not force and self._last_write and ts - self._last_write < self.min_interval:
            return False
        sample = sample_from_snapshot(snap)
        if now is not None:
            sample["ts"] = ts
        line = json.dumps(sample, ensure_ascii=False, separators=(",", ":"))
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            count = self._line_count()
            if count + 1 > self.max_lines:
                lines = self._read_raw()[-self.max_lines + 1:]
                lines.append(line)
                tmp = self.path.with_name(self.path.name + ".tmp")
                tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
                os.replace(tmp, self.path)
                self._count = len(lines)
            else:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
                self._count = count + 1
            self._last_write = ts
            return True
        except OSError:
            return False

    def _read_raw(self) -> list[str]:
        try:
            return [
                ln for ln in self.path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
        except OSError:
            return []

    def read(self, since_seconds: float | None = None, now: float | None = None) -> list[dict]:
        ts_now = time.time() if now is None else float(now)
        cutoff = (ts_now - float(since_seconds)) if since_seconds is not None else None
        out: list[dict] = []
        for line in self._read_raw():
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            try:
                ts = float(item.get("ts"))
            except (TypeError, ValueError):
                continue
            if cutoff is not None and ts < cutoff:
                continue
            out.append(item)
        return out

    def clear(self) -> None:
        try:
            self.path.unlink()
        except OSError:
            pass
        self._count = 0
        self._last_write = 0.0


def read_history(
    since_seconds: float | None = None,
    path: Path | None = None,
    now: float | None = None,
) -> list[dict]:
    return HistoryStore(path=path).read(since_seconds=since_seconds, now=now)


@dataclass
class Alert:
    key: str
    level: str  # "info" | "warn" | "error"
    title: str
    text: str


class AlertEngine:
    """Edge-triggered monitor alerts with hysteresis and anti-spam cooldowns."""

    def __init__(
        self,
        enabled: bool = True,
        offline_seconds: float = 15.0,
        empty_seconds: float = 60.0,
        coverage_stall_seconds: float = 120.0,
        error_cooldown: float = 60.0,
        doctor_cooldown: float = 1800.0,
    ) -> None:
        self.enabled = bool(enabled)
        self.offline_seconds = float(offline_seconds)
        self.empty_seconds = float(empty_seconds)
        self.coverage_stall_seconds = float(coverage_stall_seconds)
        self.error_cooldown = float(error_cooldown)
        self.doctor_cooldown = float(doctor_cooldown)
        self._down_since: float | None = None
        self._down_alerted = False
        self._empty_since: float | None = None
        self._empty_alerted = False
        self._cov_sig: tuple | None = None
        self._cov_since: float | None = None
        self._cov_alerted: tuple | None = None
        self._stale_seen: dict[str, float] = {}
        self._errors_seen: int | None = None
        self._error_alert_at = 0.0
        self._doctor_alert_at: dict[str, float] = {}
        self._orphans_seen: int | None = None
        self._first = True

    def update(self, snap: dict, now: float | None = None) -> list[Alert]:
        if not self.enabled:
            return []
        ts = float(snap.get("ts") or now or time.time()) if now is None else float(now)
        alerts: list[Alert] = []
        state = str(snap.get("state") or "offline")
        down = state in ("offline", "error")

        # 1) Engine down / recovery (with hysteresis).
        if down:
            if self._down_since is None:
                self._down_since = ts
            elif not self._down_alerted and ts - self._down_since >= self.offline_seconds:
                self._down_alerted = True
                err = snap.get("state_error")
                alerts.append(
                    Alert(
                        "engine_down",
                        "error",
                        "NPU-RAG: движок недоступен",
                        f"нет /health дольше {self.offline_seconds:.0f} с"
                        + (f" ({err})" if err else ""),
                    )
                )
        else:
            if self._down_alerted and state == "online":
                alerts.append(
                    Alert("engine_up", "info", "NPU-RAG: движок снова онлайн", state)
                )
            self._down_since = None
            self._down_alerted = False

        # 2) Empty index for too long.
        workspaces = snap.get("workspaces") if isinstance(snap.get("workspaces"), list) else []
        idx = snap.get("index") if isinstance(snap.get("index"), dict) else {}
        empty_names = [
            str(it.get("name") or it.get("key") or "?")
            for it in workspaces
            if isinstance(it, dict) and it.get("empty")
        ]
        if not empty_names and idx.get("empty"):
            empty_names = [str(Path(str(idx.get("workspace") or "workspace")).name)]
        if empty_names:
            if self._empty_since is None:
                self._empty_since = ts
            elif not self._empty_alerted and ts - self._empty_since >= self.empty_seconds:
                self._empty_alerted = True
                alerts.append(
                    Alert(
                        "index_empty",
                        "warn",
                        "NPU-RAG: пустой индекс",
                        f"{', '.join(empty_names[:3])}: 0 файлов/чанков дольше "
                        f"{self.empty_seconds:.0f} с",
                    )
                )
        else:
            self._empty_since = None
            self._empty_alerted = False

        # 3) Embedding coverage not progressing.
        partial = []
        for it in workspaces:
            if not isinstance(it, dict) or not it.get("present"):
                continue
            chunks = int(it.get("chunks") or 0)
            vectors = it.get("vectors")
            if chunks <= 0:
                continue
            if vectors is None or int(vectors) < chunks:
                partial.append((str(it.get("key")), chunks, vectors))
        if partial:
            sig = tuple(sorted(partial))
            if sig != self._cov_sig:
                self._cov_sig = sig
                self._cov_since = ts
                self._cov_alerted = None
            elif (
                self._cov_alerted != sig
                and self._cov_since is not None
                and ts - self._cov_since >= self.coverage_stall_seconds
            ):
                self._cov_alerted = sig
                key, chunks, vectors = partial[0]
                cov = "нет vectors.bin" if vectors is None else f"{int(vectors)}/{chunks}"
                alerts.append(
                    Alert(
                        "coverage_stalled",
                        "warn",
                        "NPU-RAG: покрытие эмбеддингов не растёт",
                        f"{len(partial)} workspace(ов), {key}: {cov} без изменений "
                        f"{self.coverage_stall_seconds:.0f} с",
                    )
                )
        else:
            self._cov_sig = None
            self._cov_since = None
            self._cov_alerted = None

        # 4) Stale .npuignore (once per workspace + mtime).
        for it in workspaces:
            if not isinstance(it, dict):
                continue
            ign = it.get("npuignore")
            if not isinstance(ign, dict) or not ign.get("stale"):
                continue
            key = str(it.get("key") or "")
            mtime = float(ign.get("mtime") or 0.0)
            if self._stale_seen.get(key) == mtime:
                continue
            self._stale_seen[key] = mtime
            alerts.append(
                Alert(
                    f"npuignore_stale:{key}",
                    "warn",
                    "NPU-RAG: .npuignore изменён после индексации",
                    f"{it.get('name') or key}: запустите rag_index (force)",
                )
            )

        # 5) New engine.log errors (delta > 0, cooldown).
        log = snap.get("log") if isinstance(snap.get("log"), dict) else {}
        stats = log.get("stats") if isinstance(log.get("stats"), dict) else {}
        total_errors = sum(
            int(st.get("errors") or 0)
            for st in stats.values()
            if isinstance(st, dict)
        )
        if self._errors_seen is not None and total_errors > self._errors_seen:
            delta = total_errors - self._errors_seen
            if ts - self._error_alert_at >= self.error_cooldown:
                self._error_alert_at = ts
                alerts.append(
                    Alert(
                        "log_errors",
                        "warn",
                        "NPU-RAG: новые ошибки в engine.log",
                        f"+{delta} (всего {total_errors}); подробности в журнале",
                    )
                )
        self._errors_seen = total_errors

        # 6) rag_doctor FAIL items (cooldown per check).
        chk = snap.get("checks") if isinstance(snap.get("checks"), dict) else {}
        doctor = chk.get("doctor") if isinstance(chk.get("doctor"), dict) else None
        if doctor:
            for c in doctor.get("checks") or []:
                if not isinstance(c, dict) or c.get("status") != "FAIL":
                    continue
                name = str(c.get("name") or "?")
                prev = self._doctor_alert_at.get(name)
                if prev is not None and ts - float(prev) < self.doctor_cooldown:
                    continue
                self._doctor_alert_at[name] = ts
                detail = str(c.get("detail") or "")
                hint = str(c.get("hint") or "")
                alerts.append(
                    Alert(
                        f"doctor_fail:{name}",
                        "error",
                        f"NPU-RAG: FAIL {name}",
                        detail + (f" — {hint}" if hint else ""),
                    )
                )

        # 7) Orphaned indexes appeared / count changed.
        cleanup = snap.get("cleanup") if isinstance(snap.get("cleanup"), dict) else {}
        orphan_n = int(cleanup.get("count") or 0)
        if orphan_n > 0 and orphan_n != self._orphans_seen:
            mb = float(cleanup.get("bytes") or 0) / (1024 * 1024)
            alerts.append(
                Alert(
                    "orphans",
                    "warn",
                    "NPU-RAG: осиротевшие индексы",
                    f"{orphan_n} шт. · {mb:.1f} МБ — rag_cleanup confirm=true",
                )
            )
        self._orphans_seen = orphan_n
        self._first = False
        return alerts
