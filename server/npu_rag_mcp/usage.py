"""Approximate token-usage / token-savings accounting for MCP tool calls.

The estimate is intentionally simple and transparent:
  * tokens ≈ characters / 4 (integer ceil);
  * for ``rag_search`` the "without MCP" baseline is the total size of the
    unique files referenced by the returned snippets (the agent would have to
    find and read those files itself);
  * for every other tool the baseline equals its own output (neutral), so the
    resulting savings only reflect search vs. reading matched files.

All storage is append-only JSONL under NPU_RAG_HOME/mcp_usage.jsonl. Stats must
never break a tool call: callers swallow write errors and readers skip corrupt
lines.
"""

from __future__ import annotations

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


def search_baseline_chars(
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> int:
    """Sum sizes of unique files referenced by rag_search result headers.

    ``roots`` is the primary workspace plus any extra workspaces. When a result
    line carries ``[label]`` and one of the roots has a matching directory name,
    that root is preferred for resolving its relative path.
    """
    root_list = _candidate_roots(roots)
    if not root_list:
        return 0
    by_name: dict[str, Path] = {}
    for root in root_list:
        by_name.setdefault(root.name.casefold(), root)
    seen: set[str] = set()
    total = 0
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
                total += int(p.stat().st_size)
            except OSError:
                pass
            break
    return total


def call_chars(
    tool: str,
    text: str,
    roots: Iterable[Path] | Path,
    current_workspace: Path | None = None,
) -> tuple[int, int]:
    """Return (output_chars, baseline_chars) for one completed tool call."""
    out_chars = len(text or "")
    if tool == "rag_search":
        base = search_baseline_chars(text or "", roots, current_workspace)
        if base <= 0:
            base = out_chars
    else:
        base = out_chars
    return out_chars, base


def record_usage(
    ws_key: str,
    tool: str,
    out_chars: int,
    baseline_chars: int,
    *,
    path: Path | None = None,
    ts: float | None = None,
) -> bool:
    """Append one compact JSONL line. Returns False on any write error."""
    line = json.dumps(
        {
            "ts": round(float(time.time() if ts is None else ts), 3),
            "ws": str(ws_key or ""),
            "tool": str(tool or ""),
            "out": max(0, int(out_chars)),
            "base": max(0, int(baseline_chars)),
        },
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
        "mcp_chars": 0,
        "baseline_chars": 0,
        "mcp_tokens": 0,
        "baseline_tokens": 0,
        "saved_tokens": 0,
        "saved_pct": None,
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
    base_chars = 0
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
        base_chars += base_n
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
    base_tokens = estimate_tokens(base_chars)
    saved = base_tokens - mcp_tokens
    stats.update(
        {
            "mcp_chars": mcp_chars,
            "baseline_chars": base_chars,
            "mcp_tokens": mcp_tokens,
            "baseline_tokens": base_tokens,
            "saved_tokens": saved,
            "saved_pct": (
                round(100.0 * saved / base_tokens, 1) if base_tokens > 0 else None
            ),
            "since": first_ts,
            "last": last_ts,
            "tools": dict(tools),
        }
    )
    return stats
