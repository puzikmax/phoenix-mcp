"""Approximate token-usage / token-savings accounting for MCP tool calls.

The estimate is intentionally simple and transparent:
  * tokens ≈ characters / 4 (integer ceil);
  * for ``rag_search`` the "without MCP" baseline is based on the files
    referenced by the returned snippets. Two bounds are tracked: the upper one
    assumes reading every matched unique file once in full, the conservative one
    assumes reading only the top-1 file of each search once. Files are
    deduplicated across calls, so repeated searches do not re-credit the same
    file;
  * for every other tool the baseline equals its own output (neutral), so the
    resulting savings only reflect search vs. reading matched files.
  * legacy ``rag_search`` records without a file list are treated as neutral
    (not used for savings), because their baseline cannot be deduplicated.

All storage is append-only JSONL under NPU_RAG_HOME/mcp_usage.jsonl. Stats must
never break a tool call: callers swallow write errors and readers skip corrupt
lines.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from . import config

CHARS_PER_TOKEN = 4
USAGE_FILENAME = "mcp_usage.jsonl"
MAX_READ_BYTES = 4 * 1024 * 1024

_RESULT_RE = re.compile(
    r"^\s*\d+\.\s+(?:\[([^\]]+)\]\s+)?(.+?):\d+-\d+\s+score="
)


def estimate_tokens(chars: int | float) -> int:
    """Rough token estimate for a character count (~4 chars per token)."""
    try:
        n = max(0, int(chars))
    except (TypeError, ValueError):
        return 0
    return (n + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def usage_path(path: Path | None = None) -> Path:
    return Path(path) if path is not None else config.data_home() / USAGE_FILENAME


def search_result_paths(text: str) -> list[tuple[str | None, str]]:
    """Extract (optional workspace label, relative path) from rag_search output."""
    items: list[tuple[str | None, str]] = []
    for line in (text or "").splitlines():
        m = _RESULT_RE.match(line)
        if not m:
            continue
        label = m.group(1)
        rel = m.group(2).strip()
        if rel:
            items.append((label, rel))
    return items


def _candidate_roots(roots: Iterable[Path] | Path) -> list[Path]:
    if isinstance(roots, Path):
        return [roots]
    out: list[Path] = []
    for r in roots:
        try:
            p = Path(r).expanduser().resolve()
        except OSError:
            p = Path(r)
        out.append(p)
    return out


def search_baseline_files(
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> list[tuple[str, int]]:
    """Return ``[(file_key, size), ...]`` for unique files in result headers.

    Order follows the first appearance in the search output, so entry 0 is the
    top-ranked file. ``file_key`` is a short hash of the resolved absolute path:
    it lets aggregation deduplicate the same file across calls/workspaces without
    storing absolute paths in the usage log.

    ``roots`` is the primary workspace plus any extra workspaces. When a result
    line carries ``[label]`` and one of the roots has a matching directory name,
    that root is preferred for resolving its relative path.
    """
    root_list = _candidate_roots(roots)
    if not root_list:
        return []
    by_name: dict[str, Path] = {}
    for root in root_list:
        by_name.setdefault(root.name.casefold(), root)
    seen: set[str] = set()
    out: list[tuple[str, int]] = []
    for label, rel in search_result_paths(text):
        candidates = root_list
        if label and label.casefold() in by_name:
            candidates = [by_name[label.casefold()]]
        elif current_workspace is not None:
            # Prefer the primary workspace when no label is present.
            primary = Path(current_workspace)
            if primary in root_list:
                candidates = [primary] + [r for r in root_list if r != primary]
        try:
            rel_path = Path(rel)
        except (TypeError, ValueError):
            continue
        for root in candidates:
            try:
                p = (root / rel_path).resolve()
                if not p.is_file():
                    continue
            except OSError:
                continue
            key = str(p).casefold()
            if key in seen:
                break
            seen.add(key)
            try:
                size = int(p.stat().st_size)
            except OSError:
                size = 0
            digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]
            out.append((digest, size))
            break
    return out


def search_baseline_chars(
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> int:
    """Sum sizes of unique files referenced by rag_search result headers."""
    return sum(size for _, size in search_baseline_files(text, roots, current_workspace))


def call_usage(
    tool: str,
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> tuple[int, int, list[tuple[str, int]]]:
    """Return (output_chars, baseline_chars, unique_files) for one tool call."""
    out_chars = len(text or "")
    if tool == "rag_search":
        files = search_baseline_files(text or "", roots, current_workspace)
        base = sum(size for _, size in files)
        if base <= 0:
            base = out_chars
    else:
        files = []
        base = out_chars
    return out_chars, base, files


def call_chars(
    tool: str,
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> tuple[int, int]:
    """Return (output_chars, baseline_chars) for one completed tool call."""
    out_chars, base, _files = call_usage(tool, text, roots, current_workspace)
    return out_chars, base


def record_usage(
    ws_key: str,
    tool: str,
    out_chars: int,
    baseline_chars: int,
    *,
    files: Iterable[tuple[str, int]] | None = None,
    path: Path | None = None,
    ts: float | None = None,
) -> bool:
    """Append one compact JSONL line. Returns False on any write error."""
    payload: dict[str, Any] = {
        "ts": round(float(time.time() if ts is None else ts), 3),
        "ws": str(ws_key or ""),
        "tool": str(tool or ""),
        "out": max(0, int(out_chars)),
        "base": max(0, int(baseline_chars)),
    }
    norm_files: list[list[Any]] = []
    for item in files or ():
        try:
            key, size = item
        except (TypeError, ValueError):
            continue
        norm_files.append([str(key), max(0, int(size))])
    if norm_files:
        payload["files"] = norm_files
    line = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    try:
        target = usage_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return True
    except Exception:  # noqa: BLE001 - accounting must never break tools
        return False


def _empty_stats() -> dict[str, Any]:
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


def _read_tail(path: Path, max_bytes: int) -> list[str]:
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= 0:
        return []
    try:
        with path.open("rb") as fh:
            start = max(0, size - max(0, int(max_bytes)))
            fh.seek(start)
            data = fh.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if start > 0 and lines:
        # First line may be cut in the middle of a JSON object.
        lines = lines[1:]
    return lines


def aggregate_usage(
    *,
    path: Path | None = None,
    ws_key: str | None = None,
    max_bytes: int = MAX_READ_BYTES,
) -> dict[str, Any]:
    """Aggregate usage log (optionally for one workspace key)."""
    stats = _empty_stats()
    tools: Counter[str] = Counter()
    mcp_chars = 0
    upper_file_chars = 0
    low_file_chars = 0
    neutral_chars = 0
    unique_files = 0
    legacy_calls = 0
    seen_upper: set[str] = set()
    seen_low: set[str] = set()
    first_ts: float | None = None
    last_ts: float | None = None
    for raw in _read_tail(usage_path(path), max_bytes):
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(rec, dict):
            continue
        if ws_key is not None and str(rec.get("ws") or "") != str(ws_key):
            continue
        try:
            out_n = max(0, int(rec.get("out") or 0))
            base_n = max(0, int(rec.get("base") or 0))
        except (TypeError, ValueError):
            continue
        tool = str(rec.get("tool") or "?")
        stats["calls"] += 1
        if tool == "rag_search":
            stats["searches"] += 1
        tools[tool] += 1
        mcp_chars += out_n

        parsed_files: list[tuple[str, int]] = []
        raw_files = rec.get("files")
        if isinstance(raw_files, list) and raw_files:
            for item in raw_files:
                if not isinstance(item, (list, tuple)) or len(item) < 2:
                    continue
                try:
                    key = str(item[0])
                    size = max(0, int(item[1]))
                except (TypeError, ValueError):
                    continue
                if key:
                    parsed_files.append((key, size))

        if parsed_files:
            # Upper bound: every matched unique file is read once in full.
            for idx, (key, size) in enumerate(parsed_files):
                if key not in seen_upper:
                    seen_upper.add(key)
                    upper_file_chars += size
                    unique_files += 1
                # Conservative bound: only the top-1 file of each search once.
                if idx == 0 and key not in seen_low:
                    seen_low.add(key)
                    low_file_chars += size
        else:
            # Non-search tools are neutral. Legacy rag_search records without a
            # file list are also neutral: their baseline cannot be deduplicated.
            neutral_chars += out_n
            if tool == "rag_search" and base_n != out_n:
                legacy_calls += 1

        try:
            ts = float(rec.get("ts"))
        except (TypeError, ValueError):
            ts = None
        if ts is not None:
            if first_ts is None or ts < first_ts:
                first_ts = ts
            if last_ts is None or ts > last_ts:
                last_ts = ts

    mcp_tokens = estimate_tokens(mcp_chars)
    upper_base_chars = upper_file_chars + neutral_chars
    low_base_chars = low_file_chars + neutral_chars
    base_tokens = estimate_tokens(upper_base_chars)
    low_base_tokens = estimate_tokens(low_base_chars)
    saved = base_tokens - mcp_tokens
    low_saved = low_base_tokens - mcp_tokens
    stats.update(
        {
            "unique_files": unique_files,
            "mcp_chars": mcp_chars,
            "baseline_chars": upper_base_chars,
            "low_baseline_chars": low_base_chars,
            "mcp_tokens": mcp_tokens,
            "baseline_tokens": base_tokens,
            "low_baseline_tokens": low_base_tokens,
            "saved_tokens": saved,
            "saved_pct": (
                round(100.0 * saved / base_tokens, 1) if base_tokens > 0 else None
            ),
            "low_saved_tokens": low_saved,
            "low_saved_pct": (
                round(100.0 * low_saved / low_base_tokens, 1)
                if low_base_tokens > 0
                else None
            ),
            "legacy_calls": legacy_calls,
            "since": first_ts,
            "last": last_ts,
            "tools": dict(tools),
        }
    )
    return stats


def _fmt_ts(ts: float | None) -> str:
    if ts is None:
        return "—"
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(ts)))
    except (OverflowError, OSError, ValueError):
        return "—"


def _fmt_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    if total < 60:
        return f"{total}s"
    minutes, sec = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {sec}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours}h"


def format_stats_report(
    stats: dict[str, Any],
    *,
    workspace: str | None = None,
    all_workspaces: bool = False,
    log_path: Path | None = None,
    log_bytes: int | None = None,
) -> str:
    """Human-readable token-savings report for the rag_stats tool."""
    if all_workspaces:
        scope = "all workspaces"
    elif workspace:
        scope = f"workspace {workspace}"
    else:
        scope = "current workspace"
    lines = [
        "rag_stats: approximate token savings from MCP tool calls",
        f"scope: {scope}",
    ]
    if log_path is not None:
        if log_bytes is None:
            try:
                log_bytes = log_path.stat().st_size
            except OSError:
                log_bytes = 0
        state = f"{int(log_bytes)} bytes" if log_bytes else "empty/missing"
        lines.append(f"usage_log: {log_path} ({state})")
    calls = int(stats.get("calls") or 0)
    if calls <= 0:
        lines.append("calls: 0 — no tool calls recorded yet for this scope")
        lines.append(
            "note: the running MCP server records one line per tool call; "
            "restart stale sessions after upgrades to start collecting stats"
        )
        return "\n".join(lines)
    searches = int(stats.get("searches") or 0)
    unique_files = stats.get("unique_files")
    mcp_tok = int(stats.get("mcp_tokens") or 0)
    base_tok = int(stats.get("baseline_tokens") or 0)
    low_tok = int(stats.get("low_baseline_tokens", base_tok) or 0)
    saved = int(stats.get("saved_tokens") or 0)
    low_saved = int(stats.get("low_saved_tokens", saved) or 0)
    pct = stats.get("saved_pct")
    low_pct = stats.get("low_saved_pct", pct)
    pct_s = f" ({float(pct):.1f}%)" if isinstance(pct, (int, float)) else ""
    low_pct_s = (
        f"{float(low_pct):.1f}%" if isinstance(low_pct, (int, float)) else ""
    )
    calls_line = f"calls: {calls} · searches: {searches}"
    if isinstance(unique_files, int):
        calls_line += f" · unique_files: {unique_files}"
    lines.append(calls_line)
    base_tok_s = (
        f"~{low_tok}..~{base_tok}" if low_tok != base_tok else f"~{base_tok}"
    )
    base_chars = int(stats.get("baseline_chars") or 0)
    low_chars = int(stats.get("low_baseline_chars", base_chars) or 0)
    base_chars_s = (
        f"{low_chars}..{base_chars} chars" if low_chars != base_chars else f"{base_chars} chars"
    )
    lines.append(
        f"tokens: mcp=~{mcp_tok} ({int(stats.get('mcp_chars') or 0)} chars) vs "
        f"baseline={base_tok_s} ({base_chars_s})"
    )
    if low_saved == saved:
        if saved >= 0:
            lines.append(f"saved: ~{saved} tokens{pct_s}")
        else:
            lines.append(
                f"overhead: ~{abs(saved)} tokens{pct_s} (MCP output larger than baseline)"
            )
    else:
        pct_range = (
            f" ({low_pct_s}..{float(pct):.1f}%)"
            if low_pct_s and isinstance(pct, (int, float))
            else ""
        )
        if low_saved >= 0:
            lines.append(
                f"saved: ~{low_saved}..~{saved} tokens{pct_range} "
                "(low=top-1 file per search, high=all matched files)"
            )
        elif saved >= 0:
            lines.append(
                f"estimate: overhead ~{abs(low_saved)} .. saved ~{saved} tokens{pct_range} "
                "(low=top-1 file per search, high=all matched files)"
            )
        else:
            lines.append(
                f"overhead: ~{abs(low_saved)}..~{abs(saved)} tokens{pct_range}"
            )
    legacy = int(stats.get("legacy_calls") or 0)
    if legacy > 0:
        lines.append(
            f"legacy_records: {legacy} older rag_search calls without file lists — "
            "counted neutral (excluded from baseline)"
        )
    first = stats.get("since")
    last = stats.get("last")
    if isinstance(first, (int, float)) and isinstance(last, (int, float)):
        lines.append(
            f"period: {_fmt_ts(first)} → {_fmt_ts(last)} "
            f"({_fmt_duration(float(last) - float(first))})"
        )
    tools = stats.get("tools") or {}
    if isinstance(tools, dict) and tools:
        ordered = sorted(
            ((str(name), int(count)) for name, count in tools.items()),
            key=lambda kv: (-kv[1], kv[0]),
        )
        lines.append("tools: " + ", ".join(f"{name}={count}" for name, count in ordered))
    lines.append(
        "note: estimate ~4 chars/token; files are deduplicated across calls and read once "
        "in full; low baseline = top-1 file per search, high baseline = all matched files; "
        "other tools and legacy records are neutral"
    )
    return "\n".join(lines)
