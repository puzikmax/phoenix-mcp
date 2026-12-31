# -*- coding: utf-8 -*-
"""NPU-RAG Monitor: маленькое read-only окно статистики с иконкой в трее.

Только стандартная библиотека Python (tkinter + ctypes Win32).
Монитор не запускает движок и не вызывает NPU: он лишь читает GET /health,
engine.log, index.sqlite/vectors.bin и сведения о процессах npu-rag.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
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
import zlib
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import font as tkfont
except Exception:  # pragma: no cover - only when tkinter is unavailable
    tk = None
    tkfont = None

if sys.platform == "win32":
    import ctypes.wintypes as wt
else:  # pragma: no cover
    wt = None


APP_TITLE = "NPU-RAG — статистика"
TRAY_TIP = "NPU-RAG Monitor"
REPO_ROOT = Path(__file__).resolve().parents[1]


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
        self, infos: dict[str, dict], exp: dict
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
            orphan = bool(info.get("present")) and not ws_exists and key != self._primary_key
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
            if orphan or ign.get("stale") or info.get("empty"):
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
                "present": bool(info.get("present")),
                "orphan": orphan,
                "empty": bool(info.get("empty")),
                "index_bytes": int(info.get("dir_bytes") or 0),
                "npuignore": ign,
                "warn": warn,
                "selected": key == self._selected_key,
            })
        items.sort(key=lambda it: (it["name"].casefold(), it["workspace"].casefold()))
        return items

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

    @staticmethod
    def _config_checks(
        health: dict | None,
        index_info: dict | None,
        state: str,
        orphan: bool = False,
    ) -> dict:
        exp = expected_models()
        issues: list[str] = []
        checked = False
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
                else:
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
        }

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
        workspaces = self._build_workspaces(infos, exp)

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
        checks = self._config_checks(
            health_data, index_info, state, orphan=orphan_selected
        )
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
            "url": self.url,
            "workspace": str(self.workspace),
        }


class CollectorThread(threading.Thread):
    def __init__(self, collector: Collector, interval: float, out_q: queue.Queue) -> None:
        super().__init__(name="npu-rag-collector", daemon=True)
        self.collector = collector
        self.interval = max(0.25, interval)
        self.out_q = out_q
        self._stop = threading.Event()
        self._wake = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def refresh(self) -> None:
        self.collector.request_health_soon()
        self._wake.set()

    def run(self) -> None:
        while not self._stop.is_set():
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
                    "url": self.collector.url,
                    "workspace": str(self.collector.workspace),
                }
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
# Programmatic tray / window icon (no external .ico file)
# ---------------------------------------------------------------------------

def icon_pixels(size: int = 32) -> list[tuple[int, int, int, int]]:
    """Small RGBA bar-chart icon drawn procedurally."""
    px: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * (size * size)
    margin = max(1.0, size * 0.06)
    radius = max(2.0, size * 0.22)
    bars = ((0.25, 0.30), (0.43, 0.50), (0.61, 0.38), (0.79, 0.62))
    bar_w = max(2.0, size * 0.125)
    bottom_y = size * 0.80

    def inside_round_rect(x: float, y: float) -> bool:
        if x < margin or x >= size - margin or y < margin or y >= size - margin:
            return False
        cx = min(max(x, margin + radius), size - margin - radius)
        cy = min(max(y, margin + radius), size - margin - radius)
        return (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius + 0.01

    for y in range(size):
        for x in range(size):
            fx, fy = x + 0.5, y + 0.5
            if not inside_round_rect(fx, fy):
                continue
            # Dark blue diagonal gradient background.
            t = (fx + fy) / (2.0 * size)
            bg = (
                int(17 + (10 - 17) * t),
                int(35 + (65 - 35) * t),
                int(58 + (92 - 58) * t),
                255,
            )
            r, g, b, a = bg
            for i, (cx_f, height_f) in enumerate(bars):
                bx = size * cx_f
                top = bottom_y - size * height_f
                if abs(fx - bx) <= bar_w / 2.0 and top <= fy <= bottom_y:
                    if i == len(bars) - 1:
                        r, g, b = 69, 212, 131
                    else:
                        r, g, b = 92, 200, 255
                    break
            px[y * size + x] = (r, g, b, a)
    return px


def icon_png(size: int = 32) -> bytes:
    px = icon_pixels(size)
    rows = bytearray()
    for y in range(size):
        rows.append(0)  # filter type 0
        for x in range(size):
            r, g, b, a = px[y * size + x]
            rows.extend((r, g, b, a))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
            + chunk(b"IEND", b""))


if sys.platform == "win32":
    LRESULT = ctypes.c_ssize_t
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t
    WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, WPARAM, LPARAM)
    HICON = getattr(wt, "HICON", wt.HANDLE)
    HBITMAP = getattr(wt, "HBITMAP", wt.HANDLE)
    HBRUSH = getattr(wt, "HBRUSH", wt.HANDLE)
    HCURSOR = getattr(wt, "HCURSOR", wt.HANDLE)
    HINSTANCE = getattr(wt, "HINSTANCE", wt.HANDLE)
    HMENU = getattr(wt, "HMENU", wt.HANDLE)
    HDC = getattr(wt, "HDC", wt.HANDLE)

    class GUID(ctypes.Structure):
        _fields_ = [
            ("Data1", wt.DWORD),
            ("Data2", wt.WORD),
            ("Data3", wt.WORD),
            ("Data4", ctypes.c_ubyte * 8),
        ]

    class NOTIFYICONDATAW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.DWORD),
            ("hWnd", wt.HWND),
            ("uID", wt.UINT),
            ("uFlags", wt.UINT),
            ("uCallbackMessage", wt.UINT),
            ("hIcon", HICON),
            ("szTip", wt.WCHAR * 128),
            ("dwState", wt.DWORD),
            ("dwStateMask", wt.DWORD),
            ("szInfo", wt.WCHAR * 256),
            ("uVersion", wt.UINT),
            ("szInfoTitle", wt.WCHAR * 64),
            ("dwInfoFlags", wt.DWORD),
            ("guidItem", GUID),
            ("hBalloonIcon", HICON),
        ]

    class WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wt.UINT),
            ("style", wt.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", HINSTANCE),
            ("hIcon", HICON),
            ("hCursor", HCURSOR),
            ("hbrBackground", HBRUSH),
            ("lpszMenuName", wt.LPCWSTR),
            ("lpszClassName", wt.LPCWSTR),
            ("hIconSm", HICON),
        ]

    class ICONINFO(ctypes.Structure):
        _fields_ = [
            ("fIcon", wt.BOOL),
            ("xHotspot", wt.DWORD),
            ("yHotspot", wt.DWORD),
            ("hbmMask", HBITMAP),
            ("hbmColor", HBITMAP),
        ]

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wt.DWORD),
            ("biWidth", wt.LONG),
            ("biHeight", wt.LONG),
            ("biPlanes", wt.WORD),
            ("biBitCount", wt.WORD),
            ("biCompression", wt.DWORD),
            ("biSizeImage", wt.DWORD),
            ("biXPelsPerMeter", wt.LONG),
            ("biYPelsPerMeter", wt.LONG),
            ("biClrUsed", wt.DWORD),
            ("biClrImportant", wt.DWORD),
        ]


def create_hicon(size: int = 32):
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        gdi32.CreateDIBSection.argtypes = [
            HDC, ctypes.POINTER(BITMAPINFOHEADER), wt.UINT,
            ctypes.POINTER(ctypes.c_void_p), wt.HANDLE, wt.DWORD,
        ]
        gdi32.CreateDIBSection.restype = HBITMAP
        gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wt.UINT, wt.UINT, ctypes.c_void_p]
        gdi32.CreateBitmap.restype = HBITMAP
        gdi32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
        gdi32.CreateIconIndirect.restype = HICON
        gdi32.DeleteObject.argtypes = [wt.HANDLE]
        user32.GetDC.argtypes = [wt.HWND]
        user32.GetDC.restype = HDC
        user32.ReleaseDC.argtypes = [wt.HWND, HDC]

        hdc = user32.GetDC(None)
        if not hdc:
            return None
        hbmp = None
        mask = None
        hicon = None
        try:
            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = size
            bmi.biHeight = -size  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB
            bits = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
            if not hbmp or not bits.value:
                return None
            px = icon_pixels(size)
            raw = bytearray()
            for r, g, b, a in px:
                raw.extend((b, g, r, a))  # BGRA for 32-bit DIB
            ctypes.memmove(bits.value, bytes(raw), len(raw))
            stride = ((size + 31) // 32) * 4
            mask_buf = ctypes.create_string_buffer(stride * size)
            mask = gdi32.CreateBitmap(
                size, size, 1, 1, ctypes.cast(mask_buf, ctypes.c_void_p)
            )
            if not mask:
                return None
            ii = ICONINFO()
            ii.fIcon = True
            ii.hbmMask = mask
            ii.hbmColor = hbmp
            hicon = gdi32.CreateIconIndirect(ctypes.byref(ii))
            return hicon
        finally:
            if mask:
                gdi32.DeleteObject(mask)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            user32.ReleaseDC(None, hdc)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# System tray icon (Shell_NotifyIconW in dedicated Win32 message-loop thread)
# ---------------------------------------------------------------------------

class TrayIcon:
    WM_TRAYICON = 0x8001
    NIM_ADD = 0
    NIM_MODIFY = 1
    NIM_DELETE = 2
    NIF_MESSAGE = 0x01
    NIF_ICON = 0x02
    NIF_TIP = 0x04
    NIF_INFO = 0x10
    NIIF_INFO = 0x01
    NIIF_WARNING = 0x02
    WM_NULL = 0x0000
    WM_CLOSE = 0x0010
    WM_DESTROY = 0x0002
    WM_COMMAND = 0x0111
    WM_LBUTTONUP = 0x0202
    WM_LBUTTONDBLCLK = 0x0203
    WM_RBUTTONUP = 0x0205
    WM_CONTEXTMENU = 0x007B
    ID_OPEN = 1
    ID_REFRESH = 2
    ID_EXIT = 3
    MF_STRING = 0x0000
    MF_SEPARATOR = 0x0800
    TPM_RIGHTBUTTON = 0x0002
    TPM_RETURNCMD = 0x0100

    def __init__(self, events_q: queue.Queue) -> None:
        self.events_q = events_q
        self.thread: threading.Thread | None = None
        self.hwnd = None
        self.error: str | None = None
        self.ready = False
        self._ready_event = threading.Event()
        self._wndproc = None
        self._hicon = None
        self._nid = None
        self._added = False
        self._class_name = ""
        self._hinst = None
        self._user32 = None
        self._reg_taskbar = 0

    def start(self, timeout: float = 2.0) -> bool:
        if sys.platform != "win32":
            self.error = "трей доступен только в Windows"
            return False
        self.thread = threading.Thread(target=self._run, name="npu-rag-tray", daemon=True)
        self.thread.start()
        self._ready_event.wait(timeout)
        self.ready = bool(self.hwnd and self._added)
        return self.ready

    def _setup_api(self) -> None:
        user32 = ctypes.windll.user32
        k32 = ctypes.windll.kernel32
        shell32 = ctypes.windll.shell32
        k32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
        k32.GetModuleHandleW.restype = HINSTANCE
        user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, WPARAM, LPARAM]
        user32.DefWindowProcW.restype = LRESULT
        user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
        user32.RegisterClassExW.restype = wt.ATOM
        user32.UnregisterClassW.argtypes = [wt.LPCWSTR, HINSTANCE]
        user32.CreateWindowExW.argtypes = [
            wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, HMENU, HINSTANCE, ctypes.c_void_p,
        ]
        user32.CreateWindowExW.restype = wt.HWND
        user32.DestroyWindow.argtypes = [wt.HWND]
        user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, WPARAM, LPARAM]
        user32.PostMessageW.restype = wt.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
        user32.DispatchMessageW.restype = LRESULT
        user32.RegisterWindowMessageW.argtypes = [wt.LPCWSTR]
        user32.RegisterWindowMessageW.restype = wt.UINT
        user32.CreatePopupMenu.restype = HMENU
        user32.AppendMenuW.argtypes = [HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
        user32.AppendMenuW.restype = wt.BOOL
        user32.TrackPopupMenu.argtypes = [
            HMENU, wt.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wt.HWND, ctypes.c_void_p,
        ]
        user32.TrackPopupMenu.restype = wt.UINT
        user32.DestroyMenu.argtypes = [HMENU]
        user32.SetForegroundWindow.argtypes = [wt.HWND]
        user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
        user32.LoadIconW.argtypes = [HINSTANCE, ctypes.c_void_p]
        user32.LoadIconW.restype = HICON
        user32.DestroyIcon.argtypes = [HICON]
        shell32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
        shell32.Shell_NotifyIconW.restype = wt.BOOL
        self._user32 = user32
        self._shell32 = shell32
        self._k32 = k32

    def _make_nid(self) -> NOTIFYICONDATAW:
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self.hwnd
        nid.uID = 1
        nid.uFlags = self.NIF_MESSAGE | self.NIF_ICON | self.NIF_TIP
        nid.uCallbackMessage = self.WM_TRAYICON
        nid.hIcon = self._hicon
        nid.szTip = TRAY_TIP
        return nid

    def _add_icon(self) -> None:
        if not self._nid or not self._hicon:
            return
        try:
            self._added = bool(self._shell32.Shell_NotifyIconW(self.NIM_ADD, ctypes.byref(self._nid)))
        except Exception:
            self._added = False

    def _delete_icon(self) -> None:
        if self._added and self._nid:
            try:
                self._shell32.Shell_NotifyIconW(self.NIM_DELETE, ctypes.byref(self._nid))
            except Exception:
                pass
            self._added = False

    def notify(self, title: str, text: str) -> None:
        if not self.hwnd or not self._added or sys.platform != "win32":
            return
        try:
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = self.hwnd
            nid.uID = 1
            nid.uFlags = self.NIF_INFO
            nid.szInfoTitle = title[:63]
            nid.szInfo = text[:255]
            nid.dwInfoFlags = self.NIIF_INFO
            self._shell32.Shell_NotifyIconW(self.NIM_MODIFY, ctypes.byref(nid))
        except Exception:
            pass

    def update_tip(self, text: str) -> None:
        if not self.hwnd or not self._added or sys.platform != "win32":
            return
        try:
            nid = NOTIFYICONDATAW()
            nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
            nid.hWnd = self.hwnd
            nid.uID = 1
            nid.uFlags = self.NIF_TIP
            nid.szTip = text[:127]
            self._shell32.Shell_NotifyIconW(self.NIM_MODIFY, ctypes.byref(nid))
        except Exception:
            pass

    def _show_menu(self, hwnd) -> None:
        user32 = self._user32
        menu = user32.CreatePopupMenu()
        if not menu:
            return
        try:
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_OPEN, "Открыть")
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_REFRESH, "Обновить")
            user32.AppendMenuW(menu, self.MF_SEPARATOR, 0, None)
            user32.AppendMenuW(menu, self.MF_STRING, self.ID_EXIT, "Выход")
            pt = wt.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            user32.SetForegroundWindow(hwnd)
            cmd = user32.TrackPopupMenu(
                menu,
                self.TPM_RETURNCMD | self.TPM_RIGHTBUTTON,
                pt.x, pt.y, 0, hwnd, None,
            )
            user32.PostMessageW(hwnd, self.WM_NULL, 0, 0)
            if cmd == self.ID_OPEN:
                self.events_q.put(("show",))
            elif cmd == self.ID_REFRESH:
                self.events_q.put(("refresh",))
            elif cmd == self.ID_EXIT:
                self.events_q.put(("exit",))
        finally:
            user32.DestroyMenu(menu)

    def _wndproc_impl(self, hwnd, msg, wparam, lparam):
        try:
            if msg == self.WM_TRAYICON:
                ev = int(lparam) & 0xFFFF
                if ev in (self.WM_LBUTTONUP, self.WM_LBUTTONDBLCLK):
                    self.events_q.put(("show",))
                elif ev in (self.WM_RBUTTONUP, self.WM_CONTEXTMENU):
                    self._show_menu(hwnd)
                return 0
            if self._reg_taskbar and msg == self._reg_taskbar:
                self._add_icon()
                return 0
            if msg == self.WM_CLOSE:
                self._delete_icon()
                self._user32.DestroyWindow(hwnd)
                return 0
            if msg == self.WM_DESTROY:
                self._user32.PostQuitMessage(0)
                return 0
        except Exception:
            pass
        return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _run(self) -> None:
        try:
            self._setup_api()
            self._hinst = self._k32.GetModuleHandleW(None)
            self._class_name = f"NpuRagMonitorTray_{os.getpid()}"
            self._wndproc = WNDPROC(self._wndproc_impl)
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc
            wc.hInstance = self._hinst
            wc.lpszClassName = self._class_name
            atom = self._user32.RegisterClassExW(ctypes.byref(wc))
            if not atom:
                raise OSError("RegisterClassExW failed")
            hwnd = self._user32.CreateWindowExW(
                0, self._class_name, TRAY_TIP, 0, 0, 0, 0, 0,
                None, None, self._hinst, None,
            )
            if not hwnd:
                raise OSError("CreateWindowExW failed")
            self.hwnd = hwnd
            self._reg_taskbar = self._user32.RegisterWindowMessageW("TaskbarCreated")
            self._hicon = create_hicon(32)
            if not self._hicon:
                self._hicon = self._user32.LoadIconW(None, ctypes.c_void_p(32512))
            if not self._hicon:
                raise OSError("cannot create tray icon")
            self._nid = self._make_nid()
            self._add_icon()
            if not self._added:
                raise OSError("Shell_NotifyIconW(NIM_ADD) failed")
            self._ready_event.set()
            msg = wt.MSG()
            while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                self._user32.TranslateMessage(ctypes.byref(msg))
                self._user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"
            self._ready_event.set()
        finally:
            try:
                self._delete_icon()
                if self.hwnd and self._user32:
                    self._user32.DestroyWindow(self.hwnd)
            except Exception:
                pass
            if self._hicon and sys.platform == "win32":
                try:
                    ctypes.windll.user32.DestroyIcon(self._hicon)
                except Exception:
                    pass
            self.hwnd = None

    def stop(self) -> None:
        if sys.platform == "win32" and self.hwnd:
            try:
                self._user32.PostMessageW(self.hwnd, self.WM_CLOSE, 0, 0)
            except Exception:
                pass
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.5)


# ---------------------------------------------------------------------------
# Tkinter statistics window
# ---------------------------------------------------------------------------

BG = "#0f171e"
CARD = "#17232d"
BORDER = "#253541"
TEXT = "#e6edf3"
MUTED = "#8aa0b4"
ACCENT = "#4fd3a5"
WARN = "#e3b341"
ERROR = "#f85149"
BLUE = "#58c4ff"
ROW_SELECTED = "#22384a"
ROW_HOVER = "#1d2d3a"

_STATE_STYLE = {
    "online": ("онлайн", ACCENT),
    "busy": ("занят запросом", WARN),
    "starting": ("запускается…", WARN),
    "offline": ("выключен", MUTED),
    "error": ("ошибка сбора", ERROR),
}


def fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}%"


class MonitorApp:
    def __init__(
        self,
        root,
        collector: Collector,
        collector_thread: CollectorThread,
        tray: TrayIcon,
        events_q: queue.Queue,
        out_q: queue.Queue,
        workspace: Path,
        interval: float,
        tray_ready: bool,
    ) -> None:
        self.root = root
        self.collector = collector
        self.collector_thread = collector_thread
        self.tray = tray
        self.events_q = events_q
        self.out_q = out_q
        self.workspace = workspace
        self.interval = interval
        self.tray_ready = tray_ready
        self._hidden = False
        self._closing = False
        self._last_snap: dict | None = None
        self._last_tip = ""
        self._ws_rows: dict[str, dict] = {}
        self._ws_order: list[str] = []
        self._ws_empty_lbl = None

        self.scale = 1.0
        try:
            self.scale = max(1.0, float(root.winfo_fpixels("1i")) / 96.0)
        except Exception:
            self.scale = 1.0

        self.f_small = tkfont.Font(family="Segoe UI", size=8)
        self.f_base = tkfont.Font(family="Segoe UI", size=9)
        self.f_bold = tkfont.Font(family="Segoe UI", size=9, weight="bold")
        self.f_title = tkfont.Font(family="Segoe UI", size=11, weight="bold")
        self.f_mono = tkfont.Font(family="Consolas", size=9)

        root.title(APP_TITLE)
        root.configure(bg=BG)
        try:
            png_b64 = base64.b64encode(icon_png(32)).decode("ascii")
            self._icon_img = tk.PhotoImage(data=png_b64, format="png")
            root.iconphoto(True, self._icon_img)
        except Exception:
            self._icon_img = None

        self._build_ui()
        root.update_idletasks()
        min_width = int(round(630 * self.scale))
        width = max(min_width, root.winfo_reqwidth())
        height = root.winfo_reqheight()
        root.geometry(f"{width}x{height}")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Unmap>", self._on_unmap)
        root.after(100, self._poll_snapshot)
        root.after(120, self._poll_tray_events)

    # -- layout -----------------------------------------------------------

    def _build_ui(self) -> None:
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True, padx=12, pady=10)

        header = tk.Frame(main, bg=BG)
        header.pack(fill="x", pady=(0, 8))
        top = tk.Frame(header, bg=BG)
        top.pack(fill="x")
        self.dot_lbl = tk.Label(top, text="●", bg=BG, fg=MUTED,
                                font=("Segoe UI", 13, "bold"))
        self.dot_lbl.pack(side="left")
        tk.Label(top, text="NPU-RAG", bg=BG, fg=TEXT, font=self.f_title).pack(
            side="left", padx=(4, 0)
        )
        self.state_var = tk.StringVar(value="запуск…")
        self.state_lbl = tk.Label(top, textvariable=self.state_var, bg=BG, fg=MUTED,
                                  font=self.f_bold)
        self.state_lbl.pack(side="right")
        self.sub_var = tk.StringVar(value="сбор статистики…")
        tk.Label(header, textvariable=self.sub_var, bg=BG, fg=MUTED,
                 font=self.f_small, anchor="w").pack(fill="x", pady=(3, 0))

        # Workspaces card (clickable, scrollable list)
        self.ws_title = tk.StringVar(value="WORKSPACE")
        ws_card = self._card(main, self.ws_title)
        self.ws_wrap = tk.Frame(ws_card, bg=CARD)
        self.ws_wrap.pack(fill="x")
        self.ws_wrap.grid_columnconfigure(0, weight=1)
        self.ws_wrap.grid_rowconfigure(0, weight=1)
        self.ws_canvas = tk.Canvas(
            self.ws_wrap, bg=CARD, highlightthickness=0, bd=0, height=18
        )
        self.ws_canvas.grid(row=0, column=0, sticky="ew")
        self.ws_scroll = tk.Scrollbar(
            self.ws_wrap, orient="vertical", command=self.ws_canvas.yview
        )
        self.ws_canvas.configure(yscrollcommand=self.ws_scroll.set)
        self.ws_list_frame = tk.Frame(self.ws_canvas, bg=CARD)
        self._ws_window_id = self.ws_canvas.create_window(
            (0, 0), window=self.ws_list_frame, anchor="nw"
        )
        self.ws_list_frame.bind("<Configure>", self._on_ws_frame_configure)
        self.ws_canvas.bind("<Configure>", self._on_ws_canvas_configure)
        self.ws_canvas.bind("<MouseWheel>", self._on_ws_mousewheel)

        # Engine card
        eng = self._card(main, "ДВИЖОК")
        self.v_model = tk.StringVar(value="—")
        self.v_rerank_model = tk.StringVar(value="—")
        self.v_npu = tk.StringVar(value="—")
        self.v_rerank = tk.StringVar(value="—")
        self.v_engine_proc = tk.StringVar(value="—")
        self._kv_row(eng, "Модель", self.v_model)
        self._kv_row(eng, "Модель реранка", self.v_rerank_model)
        self._kv_row(eng, "NPU", self.v_npu)
        self._kv_row(eng, "Реранкер", self.v_rerank)
        self._kv_row(eng, "Процесс", self.v_engine_proc)

        # Config checks card
        chk = self._card(main, "ПРОВЕРКА КОНФИГУРАЦИИ")
        self.v_checks = tk.StringVar(value="—")
        self.checks_lbl = tk.Label(
            chk, textvariable=self.v_checks, bg=CARD, fg=MUTED,
            font=self.f_small, anchor="w", justify="left",
            wraplength=int(500 * self.scale),
        )
        self.checks_lbl.pack(fill="x")

        # Index card
        ws_name = self.workspace.name or str(self.workspace)
        self.idx_title = tk.StringVar(value=f"ИНДЕКС · {ws_name}")
        idx = self._card(main, self.idx_title)
        self.v_idx_path = tk.StringVar(value="—")
        self.v_idx_counts = tk.StringVar(value="—")
        self.v_idx_vectors = tk.StringVar(value="—")
        self.v_idx_size = tk.StringVar(value="—")
        self.v_idx_model = tk.StringVar(value="—")
        self.v_idx_cache = tk.StringVar(value="—")
        self.v_idx_ignore = tk.StringVar(value="—")
        self.v_idx_updated = tk.StringVar(value="—")
        self._kv_row(idx, "Путь", self.v_idx_path, self.f_small)
        self._kv_row(idx, "Файлы", self.v_idx_counts)
        self._kv_row(idx, "Векторы", self.v_idx_vectors, self.f_base)
        self._kv_row(idx, "Размер", self.v_idx_size, self.f_base)
        self._kv_row(idx, "Embed", self.v_idx_model)
        self._kv_row(idx, "Кэш реранка", self.v_idx_cache)
        self._kv_row(idx, ".npuignore", self.v_idx_ignore, self.f_small)
        self._kv_row(idx, "Обновлён", self.v_idx_updated, self.f_base)

        # Requests card
        req = self._card(main, "ЗАПРОСЫ · ЖУРНАЛ ДВИЖКА")
        table = tk.Frame(req, bg=CARD)
        table.pack(fill="x")
        headers = [
            ("", 8, "w"), ("запр", 6, "e"), ("ошиб", 5, "e"), ("ср.", 8, "e"),
            ("p50", 8, "e"), ("p90", 8, "e"), ("p99", 8, "e"),
            ("посл", 8, "e"), ("NPU", 8, "e"), ("тренд", 13, "w"),
        ]
        for col, (text, width, anchor) in enumerate(headers):
            tk.Label(table, text=text, bg=CARD, fg=MUTED, font=self.f_small,
                     width=width, anchor=anchor).grid(
                row=0, column=col, sticky="ew", padx=(0, 2)
            )
        self.req_vars: dict[str, list[tk.StringVar]] = {}
        for row_i, (kind, label) in enumerate(
            (("search", "поиск"), ("embed", "embed"), ("rerank", "rerank")), start=1
        ):
            tk.Label(table, text=label, bg=CARD, fg=TEXT, font=self.f_small,
                     width=headers[0][1], anchor="w").grid(
                row=row_i, column=0, sticky="ew", padx=(0, 2)
            )
            vals: list[tk.StringVar] = []
            for col, (_, width, anchor) in enumerate(headers[1:], start=1):
                var = tk.StringVar(value="—")
                vals.append(var)
                cell_font = self.f_small if col == len(headers) - 1 else self.f_mono
                tk.Label(table, textvariable=var, bg=CARD, fg=TEXT,
                         font=cell_font, width=width, anchor=anchor).grid(
                    row=row_i, column=col, sticky="ew", padx=(0, 2)
                )
            self.req_vars[kind] = vals
        self.last_req_var = tk.StringVar(value="последний запрос: —")
        tk.Label(req, textvariable=self.last_req_var, bg=CARD, fg=TEXT,
                 font=self.f_small, anchor="w").pack(fill="x", pady=(6, 0))
        self.last_ev_var = tk.StringVar(value="событие: —")
        self.last_ev_lbl = tk.Label(req, textvariable=self.last_ev_var, bg=CARD,
                                    fg=MUTED, font=self.f_small, anchor="w")
        self.last_ev_lbl.pack(fill="x", pady=(2, 0))

        # Processes card
        procs = self._card(main, "ПРОЦЕССЫ NPU-RAG")
        self.v_mcp = tk.StringVar(value="—")
        self.v_total = tk.StringVar(value="—")
        self._kv_row(procs, "MCP / helper", self.v_mcp, self.f_base)
        self._kv_row(procs, "Всего", self.v_total, self.f_base)

        footer = tk.Frame(main, bg=BG)
        footer.pack(fill="x", pady=(2, 0))
        self.footer_var = tk.StringVar(value="обновлено —")
        tk.Label(footer, textvariable=self.footer_var, bg=BG, fg=MUTED,
                 font=self.f_small).pack(side="left")
        tk.Label(
            footer,
            text="закрыть → в трей" if self.tray_ready else "закрыть → выход",
            bg=BG, fg=MUTED, font=self.f_small,
        ).pack(side="right")

    def _card(self, parent, title):
        outer = tk.Frame(parent, bg=CARD, highlightthickness=1,
                         highlightbackground=BORDER)
        outer.pack(fill="x", pady=(0, 8))
        inner = tk.Frame(outer, bg=CARD)
        inner.pack(fill="x", padx=10, pady=8)
        if isinstance(title, tk.StringVar):
            tk.Label(inner, textvariable=title, bg=CARD, fg=MUTED,
                     font=self.f_small).pack(anchor="w", pady=(0, 4))
        else:
            tk.Label(inner, text=title, bg=CARD, fg=MUTED,
                     font=self.f_small).pack(anchor="w", pady=(0, 4))
        return inner

    def _kv_row(self, parent, label: str, var: tk.StringVar,
                value_font=None) -> None:
        row = tk.Frame(parent, bg=CARD)
        row.pack(fill="x", pady=1)
        tk.Label(row, text=label, bg=CARD, fg=MUTED, font=self.f_small,
                 width=14, anchor="w").pack(side="left")
        tk.Label(row, textvariable=var, bg=CARD, fg=TEXT,
                 font=value_font or self.f_base, anchor="w",
                 justify="left").pack(side="left", fill="x", expand=True)

    # -- workspace list --------------------------------------------------

    def _on_ws_canvas_configure(self, event) -> None:
        try:
            self.ws_canvas.itemconfigure(self._ws_window_id, width=event.width)
        except tk.TclError:
            pass

    def _on_ws_frame_configure(self, _event) -> None:
        try:
            self.ws_canvas.configure(scrollregion=self.ws_canvas.bbox("all"))
        except tk.TclError:
            pass

    def _on_ws_mousewheel(self, event):
        try:
            total = self.ws_list_frame.winfo_reqheight()
            height = self.ws_canvas.winfo_height()
            if total > height and event.delta:
                step = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
                if step == 0:
                    step = -1 if event.delta > 0 else 1
                self.ws_canvas.yview_scroll(step * 2, "units")
        except tk.TclError:
            pass
        return "break"

    def _fit_ws_canvas(self) -> None:
        if self._closing:
            return
        try:
            self.ws_list_frame.update_idletasks()
            heights = [
                r["frame"].winfo_reqheight()
                for r in self._ws_rows.values()
                if r["frame"].winfo_exists()
            ]
            heights = [h for h in heights if h > 1]
            row_h = max(heights) if heights else 18
            total = self.ws_list_frame.winfo_reqheight()
            visible = min(total, row_h * 6) if self._ws_rows else total
            self.ws_canvas.configure(height=max(1, visible))
            self.ws_canvas.configure(scrollregion=self.ws_canvas.bbox("all"))
            if total > visible:
                self.ws_scroll.grid(row=0, column=1, sticky="ns")
            else:
                self.ws_scroll.grid_forget()
                self.ws_canvas.yview_moveto(0)
        except tk.TclError:
            pass

    def _set_ws_bg(self, row: dict, bg: str) -> None:
        for key in ("frame", "mark", "text_lbl", "warn_lbl"):
            try:
                row[key].configure(bg=bg)
            except tk.TclError:
                pass

    def _hover_ws(self, key: str, entering: bool) -> None:
        row = self._ws_rows.get(key)
        if row is None:
            return
        if row.get("selected"):
            bg = ROW_SELECTED
        else:
            bg = ROW_HOVER if entering else CARD
        self._set_ws_bg(row, bg)

    def _select_workspace(self, key: str) -> None:
        row = self._ws_rows.get(key)
        if row is not None and row.get("selected"):
            return
        self.collector.select_workspace(key)
        try:
            self.collector_thread.refresh()
        except Exception:
            pass

    def _render_workspaces(self, items) -> None:
        clean: list[dict] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and item.get("key"):
                    clean.append(item)
        keys = [str(item["key"]) for item in clean]
        orphans = [it for it in clean if it.get("orphan")]
        ws_title = f"WORKSPACE ({len(clean)})" if clean else "WORKSPACE"
        if orphans:
            orphan_bytes = sum(int(it.get("index_bytes") or 0) for it in orphans)
            ws_title += f" · ⚠ очистка: {len(orphans)} ({fmt_bytes(orphan_bytes)})"
        self.ws_title.set(ws_title)

        if keys != self._ws_order:
            for row in self._ws_rows.values():
                try:
                    row["frame"].destroy()
                except tk.TclError:
                    pass
            self._ws_rows.clear()
            self._ws_order = keys
            if not clean:
                if self._ws_empty_lbl is None:
                    self._ws_empty_lbl = tk.Label(
                        self.ws_list_frame, text="индексы не найдены",
                        bg=CARD, fg=MUTED, font=self.f_small, anchor="w",
                    )
                self._ws_empty_lbl.pack(fill="x")
            else:
                if self._ws_empty_lbl is not None:
                    self._ws_empty_lbl.pack_forget()
                for key in keys:
                    frame = tk.Frame(self.ws_list_frame, bg=CARD)
                    frame.pack(fill="x")
                    mark = tk.Label(
                        frame, text=" ", bg=CARD, fg=ACCENT,
                        font=self.f_bold, width=2, anchor="w",
                    )
                    mark.pack(side="left")
                    text_var = tk.StringVar(value="—")
                    text_lbl = tk.Label(
                        frame, textvariable=text_var, bg=CARD, fg=TEXT,
                        font=self.f_small, anchor="w",
                    )
                    text_lbl.pack(side="left", fill="x", expand=True)
                    warn_var = tk.StringVar(value="")
                    warn_lbl = tk.Label(
                        frame, textvariable=warn_var, bg=CARD, fg=WARN,
                        font=self.f_bold,
                    )
                    warn_lbl.pack(side="right")
                    row = {
                        "frame": frame, "mark": mark,
                        "text_var": text_var, "text_lbl": text_lbl,
                        "warn_var": warn_var, "warn_lbl": warn_lbl,
                        "selected": False,
                    }
                    for widget in (frame, mark, text_lbl, warn_lbl):
                        widget.configure(cursor="hand2")
                        widget.bind(
                            "<Button-1>",
                            lambda _e, k=key: self._select_workspace(k),
                        )
                        widget.bind(
                            "<Enter>",
                            lambda _e, k=key: self._hover_ws(k, True),
                        )
                        widget.bind(
                            "<Leave>",
                            lambda _e, k=key: self._hover_ws(k, False),
                        )
                        widget.bind("<MouseWheel>", self._on_ws_mousewheel)
                    self._ws_rows[key] = row
            self.root.after_idle(self._fit_ws_canvas)

        for item in clean:
            key = str(item["key"])
            row = self._ws_rows.get(key)
            if row is None:
                continue
            selected = bool(item.get("selected"))
            row["selected"] = selected
            present = bool(item.get("present", True))
            name = clip_middle(str(item.get("name") or "?"), 26)
            if item.get("orphan"):
                size_s = fmt_bytes(int(item.get("index_bytes") or 0))
                text = f"{name}  осиротевший · {size_s}"
            elif not present:
                text = f"{name}  не индексирован"
            elif item.get("empty"):
                text = f"{name}  пуст · rebuild/скан"
            else:
                files_n = int(item.get("files") or 0)
                chunks_n = int(item.get("chunks") or 0)
                cov = item.get("coverage")
                cov_s = f"{float(cov):.0f}%" if cov is not None else "—"
                text = f"{name}  {files_n} ф · {chunks_n} ч · {cov_s}"
            row["text_var"].set(text)
            row["text_lbl"].config(fg=TEXT if present else MUTED)
            row["mark"].config(
                text="●" if selected else " ",
                fg=ACCENT if selected else CARD,
            )
            row["warn_var"].set("⚠" if item.get("warn") else "")
            self._set_ws_bg(row, ROW_SELECTED if selected else CARD)

    # -- snapshot rendering ----------------------------------------------

    def _poll_snapshot(self) -> None:
        if self._closing:
            return
        latest = None
        try:
            while True:
                latest = self.out_q.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._last_snap = latest
            try:
                self._apply_snapshot(latest)
            except Exception:
                pass
        self.root.after(120, self._poll_snapshot)

    def _poll_tray_events(self) -> None:
        if self._closing:
            return
        while True:
            try:
                ev = self.events_q.get_nowait()
            except queue.Empty:
                break
            action = ev[0] if ev else None
            if action == "show":
                self.show_window()
            elif action == "refresh":
                self.collector_thread.refresh()
            elif action == "exit":
                self.quit_app()
                return
        self.root.after(120, self._poll_tray_events)

    def _apply_snapshot(self, snap: dict) -> None:
        state = snap.get("state") or "offline"
        label, color = _STATE_STYLE.get(state, (str(state), MUTED))
        self.dot_lbl.config(fg=color)
        self.state_var.set(label)
        self.state_lbl.config(fg=color)

        health = snap.get("health")
        if not isinstance(health, dict):
            health = {}
        proc = snap.get("engine_proc")

        header_parts = []
        pid = health.get("pid") or (proc or {}).get("pid")
        if pid:
            header_parts.append(f"pid {pid}")
        url = (snap.get("url") or "").replace("http://", "").replace("https://", "")
        if url:
            header_parts.append(url)
        if isinstance(proc, dict) and proc.get("uptime") is not None:
            header_parts.append("uptime " + fmt_duration(proc.get("uptime")))
        if not health and state in ("offline", "error"):
            header_parts = ["движок не запущен", url] if url else ["движок не запущен"]
        self.sub_var.set(" · ".join(p for p in header_parts if p) or "—")

        # Engine card
        if health:
            model_parts = [str(health.get("model") or "—")]
            if health.get("dim"):
                model_parts.append(f"dim {health.get('dim')}")
            if health.get("init_ms") is not None:
                model_parts.append("init " + fmt_ms(float(health.get("init_ms"))))
            if health.get("loaded") is False:
                model_parts.append("загрузка…")
            self.v_model.set(" · ".join(model_parts))

            npu_parts = []
            device = str(health.get("device") or "")
            short_dev = device.split("(", 1)[0].strip()
            if short_dev:
                npu_parts.append(short_dev)
            ctx = health.get("npu_contexts")
            if ctx is None:
                ctx = health.get("contexts")
            if ctx is not None:
                npu_parts.append(f"контекстов {ctx}")
            if health.get("modes") is not None:
                npu_parts.append(f"режимов {health.get('modes')}")
            self.v_npu.set(" · ".join(npu_parts) or "—")

            rr = health.get("reranker")
            rr_model = str(rr.get("model") or "—") if isinstance(rr, dict) else "—"
            self.v_rerank_model.set(rr_model)
            if isinstance(rr, dict) and rr.get("loaded"):
                shared = (health.get("arch") == "qwen3"
                          and health.get("npu_contexts") == 1)
                rr_text = "загружен"
                if rr.get("init_ms") is not None:
                    rr_text += " · init " + fmt_ms(float(rr.get("init_ms")))
                if shared:
                    rr_text += " · общий контекст"
                self.v_rerank.set(rr_text)
            else:
                self.v_rerank.set("не загружен")
        else:
            if state in ("busy", "starting"):
                self.v_model.set("ожидание ответа /health…")
            else:
                self.v_model.set("—")
            self.v_rerank_model.set("—")
            self.v_npu.set("—")
            self.v_rerank.set("—")

        # Config checks card
        chk = snap.get("checks")
        if not isinstance(chk, dict):
            chk = {}
        issues = chk.get("issues") if isinstance(chk.get("issues"), list) else []
        checked = bool(chk.get("checked"))
        if issues:
            self.v_checks.set("\n".join("⚠ " + str(i) for i in issues))
            self.checks_lbl.config(fg=WARN)
        elif checked:
            exp = chk.get("expected") if isinstance(chk.get("expected"), dict) else {}
            embed_name = exp.get("embed_name") or "—"
            rr_name = exp.get("rerank_name") or "—"
            rr_part = f" + {rr_name}" if exp.get("rerank_enabled", True) else " (без реранкера)"
            self.v_checks.set(f"✓ всё согласовано: {embed_name}{rr_part}")
            self.checks_lbl.config(fg=ACCENT)
        else:
            self.v_checks.set("—")
            self.checks_lbl.config(fg=MUTED)

        if isinstance(proc, dict):
            mem = float(proc.get("mem_mb") or 0.0)
            cpu = proc.get("cpu_pct")
            text = f"RSS {mem:.1f} МБ"
            if cpu is not None:
                text += " · CPU " + fmt_pct(cpu)
            self.v_engine_proc.set(text)
        elif state in ("busy", "starting"):
            self.v_engine_proc.set("запускается…")
        elif health and health.get("pid"):
            self.v_engine_proc.set(f"pid {health.get('pid')} (нет данных)")
        else:
            self.v_engine_proc.set("не запущен")

        # Workspaces card
        self._render_workspaces(snap.get("workspaces"))

        # Index card
        idx = snap.get("index")
        if not isinstance(idx, dict):
            idx = {}
        sel_ws = str(
            snap.get("selected_workspace")
            or idx.get("workspace")
            or snap.get("workspace")
            or self.workspace
        )
        sel_name = Path(sel_ws).name or sel_ws
        self.idx_title.set(f"ИНДЕКС · {sel_name}")
        self.v_idx_path.set(clip_middle(sel_ws, 68))
        ign = idx.get("npuignore") if isinstance(idx.get("npuignore"), dict) else {}
        if ign.get("present"):
            ign_text = f"{int(ign.get('rules') or 0)} правил"
            if ign.get("mtime"):
                ign_text += " · изменён " + fmt_ts(ign.get("mtime"))
            if ign.get("error"):
                ign_text += " · ошибка: " + str(ign.get("error"))
            elif ign.get("stale"):
                ign_text += " · ⚠ изменён после индексации — нужен rag_index"
            self.v_idx_ignore.set(ign_text)
        elif idx.get("workspace"):
            self.v_idx_ignore.set("нет")
        else:
            self.v_idx_ignore.set("—")
        if idx.get("present"):
            files_n = int(idx.get("files") or 0)
            chunks_n = int(idx.get("chunks") or 0)
            if idx.get("empty"):
                suffix = "rebuild/скан…" if idx.get("rebuild_hint") else "первичный скан/пусто"
                self.v_idx_counts.set(f"{files_n} файлов · {chunks_n} чанков · {suffix}")
            else:
                self.v_idx_counts.set(f"{files_n} файлов · {chunks_n} чанков")
            vectors_n = idx.get("vectors")
            if vectors_n is None:
                self.v_idx_vectors.set("нет vectors.bin")
            else:
                vectors_n = int(vectors_n)
                dim = idx.get("vec_dim") or idx.get("embed_dim")
                pct = (100.0 * vectors_n / chunks_n) if chunks_n else 0.0
                self.v_idx_vectors.set(
                    f"{vectors_n}/{chunks_n} ({pct:.1f}%) · dim {dim or '—'}"
                )
            db_b = int(idx.get("db_bytes") or 0)
            vec_b = int(idx.get("vectors_bytes") or 0)
            self.v_idx_size.set(f"БД {fmt_bytes(db_b)} · vectors {fmt_bytes(vec_b)}")
            self.v_idx_model.set(str(idx.get("embed_model") or "—"))
            cache_n = idx.get("rerank_cache")
            cache_enabled = idx.get("rerank_cache_enabled", True)
            if not cache_enabled:
                self.v_idx_cache.set("выключен (NPU_RAG_RERANK_CACHE=0)")
            elif cache_n is None:
                self.v_idx_cache.set("—")
            else:
                n = int(cache_n)
                limit = int(idx.get("rerank_cache_max") or 50000)
                reused = int(idx.get("rerank_cache_reused") or 0)
                fill = (100.0 * n / limit) if limit else 0.0
                reuse_pct = (100.0 * reused / n) if n else 0.0
                parts = [f"{n}/{limit} ({fill:.0f}%)", f"повтор {reuse_pct:.0f}%"]
                last_hit = idx.get("rerank_cache_last_hit")
                if last_hit:
                    parts.append("hit " + fmt_ts(last_hit, with_date=False))
                self.v_idx_cache.set(" · ".join(parts))
            self.v_idx_updated.set(fmt_ts(idx.get("updated_at")))
        else:
            err = idx.get("error")
            self.v_idx_counts.set("индекс не найден")
            self.v_idx_vectors.set("—")
            self.v_idx_size.set(clip_middle(str(err), 68) if err else "—")
            self.v_idx_model.set("—")
            self.v_idx_cache.set("—")
            self.v_idx_updated.set("—")

        # Requests card
        log = snap.get("log")
        if not isinstance(log, dict):
            log = {}
        stats = log.get("stats") if isinstance(log.get("stats"), dict) else {}
        for kind, vals in self.req_vars.items():
            st = stats.get(kind) if isinstance(stats.get(kind), dict) else {}
            req_n = int(st.get("requests") or 0)
            vals[0].set(str(req_n) if req_n else "—")
            err_n = int(st.get("errors") or 0)
            vals[1].set(str(err_n) if err_n else "—")
            ms_count = int(st.get("ms_count") or 0)
            avg_ms = (float(st.get("total_ms") or 0.0) / ms_count) if ms_count else None
            vals[2].set(fmt_ms(avg_ms))
            vals[3].set(fmt_ms(st.get("p50_ms")))
            vals[4].set(fmt_ms(st.get("p90_ms")))
            vals[5].set(fmt_ms(st.get("p99_ms")))
            vals[6].set(fmt_ms(st.get("last_ms")))
            vals[7].set(fmt_ms(st.get("last_npu_ms")))
            recent = st.get("recent_ms") if isinstance(st.get("recent_ms"), list) else []
            vals[8].set(sparkline(recent, 11))

        lr = log.get("last_request")
        if isinstance(lr, dict):
            kind = str(lr.get("kind") or "?")
            count = lr.get("count") or 0
            cnt = f" ×{count}" if count else ""
            status = lr.get("status")
            ms_s = fmt_ms(lr.get("ms"))
            npu = lr.get("npu_ms")
            npu_s = f" (NPU {fmt_ms(npu)})" if npu is not None else ""
            at = lr.get("at")
            when = fmt_ts(at, with_date=False) if at else "журнал"
            text = f"посл.: {kind}{cnt} → {status} · {ms_s}{npu_s} · {when}"
            self.last_req_var.set(clip_middle(text, 104))
        else:
            self.last_req_var.set("последний запрос: —")

        le = log.get("last_event")
        if isinstance(le, dict):
            at = le.get("at")
            when = fmt_ts(at, with_date=False) if at else "журнал"
            ev_text = f"событие: {le.get('text') or '—'} · {when}"
            self.last_ev_var.set(clip_middle(ev_text, 110))
            self.last_ev_lbl.config(fg=ERROR if le.get("error") else MUTED)
        else:
            self.last_ev_var.set("событие: —")
            self.last_ev_lbl.config(fg=MUTED)

        # Processes card
        mcp_n = int(snap.get("mcp_count") or 0)
        mcp_mem = float(snap.get("mcp_mem_mb") or 0.0)
        mcp_cpu = snap.get("mcp_cpu_pct")
        mcp_text = f"{mcp_n} проц. · {mcp_mem:.1f} МБ"
        if mcp_cpu is not None:
            mcp_text += " · CPU " + fmt_pct(mcp_cpu)
        self.v_mcp.set(mcp_text)
        total_mem = float(snap.get("total_mem_mb") or 0.0)
        total_cpu = snap.get("total_cpu_pct")
        total_text = f"{total_mem:.1f} МБ"
        if total_cpu is not None:
            total_text += " · CPU " + fmt_pct(total_cpu)
        self.v_total.set(total_text)

        # Footer / tray tooltip
        footer_text = "обновлено " + fmt_ts(snap.get("ts"), with_date=False)
        lat = snap.get("health_latency_ms")
        if health and lat is not None:
            footer_text += f" · /health {float(lat):.2f} мс"
        self.footer_var.set(footer_text)

        tip_parts = [f"NPU-RAG: {label}"]
        if idx.get("present"):
            tip_parts.append(f"{int(idx.get('chunks') or 0)} чанков")
        if health and health.get("pid"):
            tip_parts.append(f"pid {health.get('pid')}")
        tip = " · ".join(tip_parts)
        if tip != self._last_tip:
            self._last_tip = tip
            self.tray.update_tip(tip)

    # -- window / tray lifecycle -----------------------------------------

    def _on_unmap(self, event) -> None:
        if event.widget is not self.root or self._closing or self._hidden:
            return
        self.root.after(30, self._check_minimized)

    def _check_minimized(self) -> None:
        if self._closing or self._hidden:
            return
        try:
            if self.root.state() == "iconic":
                self.hide_window()
        except tk.TclError:
            pass

    def hide_window(self) -> None:
        if self._closing:
            return
        if not self.tray_ready:
            self.quit_app()
            return
        self._hidden = True
        try:
            self.root.withdraw()
        except tk.TclError:
            pass

    def show_window(self) -> None:
        if self._closing:
            return
        self._hidden = False
        try:
            self.root.deiconify()
            self.root.state("normal")
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(120, self._drop_topmost)
            self.root.focus_force()
        except tk.TclError:
            pass

    def _drop_topmost(self) -> None:
        if self._closing:
            return
        try:
            self.root.attributes("-topmost", False)
        except tk.TclError:
            pass

    def on_close(self) -> None:
        self.hide_window()

    def quit_app(self) -> None:
        if self._closing:
            return
        self._closing = True
        try:
            self.collector_thread.stop()
        except Exception:
            pass
        try:
            self.tray.stop()
        except Exception:
            pass
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NPU-RAG Monitor: маленькое окно статистики npu-rag с иконкой в трее"
    )
    parser.add_argument(
        "--workspace",
        default=str(REPO_ROOT),
        help="стартовый workspace; показываются все найденные индексы, клик переключает",
    )
    parser.add_argument(
        "--projects-root",
        default=None,
        help="папка с проектами для списка workspace (по умолчанию — ближайшая IdeaProjects)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="интервал обновления в секундах (по умолчанию 1.0)",
    )
    parser.add_argument(
        "--start-hidden",
        action="store_true",
        help="запуститься сразу свёрнутым в трей",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="не создавать иконку в трее (отладка)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="напечатать один снимок статистики в JSON и выйти",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace = Path(args.workspace).expanduser().resolve()
    projects_root = (
        Path(args.projects_root).expanduser().resolve()
        if args.projects_root else None
    )
    interval = max(0.5, float(args.interval))

    if args.once:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        collector = Collector(
            workspace, interval=interval, projects_root=projects_root
        )
        snap = collector.collect(force_health=True)
        print(json.dumps(snap, ensure_ascii=False, indent=2))
        return 0

    if tk is None:
        print("tkinter недоступен в этом Python", file=sys.stderr)
        return 2

    enable_dpi_awareness()
    root = tk.Tk()
    root.withdraw()

    collector = Collector(
        workspace, interval=interval, projects_root=projects_root
    )
    out_q: queue.Queue = queue.Queue(maxsize=8)
    collector_thread = CollectorThread(collector, interval, out_q)
    collector_thread.start()

    events_q: queue.Queue = queue.Queue()
    tray = TrayIcon(events_q)
    tray_ready = False
    if not args.no_tray:
        tray_ready = tray.start()

    app = MonitorApp(
        root, collector, collector_thread, tray, events_q, out_q,
        workspace, interval, tray_ready,
    )
    if args.start_hidden and tray_ready:
        app._hidden = True
        root.withdraw()
    else:
        app.show_window()

    try:
        root.mainloop()
    finally:
        collector_thread.stop()
        tray.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
