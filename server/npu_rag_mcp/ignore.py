"""`.npuignore` — gitignore-style exclusion rules for indexing (stdlib only).

A `.npuignore` file in the workspace root excludes files from indexing and
live-reindex, on top of whatever `.gitignore` already excludes (git ls-files
respects `.gitignore` itself). Syntax: `#` comments, `!` negation, `*`/`?`
within one path segment, `**` across segments, leading `/` anchors to the
root, trailing `/` matches a directory and everything under it. Last matching
rule wins (like git). Simplification vs git: a `!` rule can re-include a file
even when a parent directory is excluded by an earlier rule.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path

IGNORE_FILENAME = ".npuignore"


class _Rule:
    __slots__ = ("regex", "negate")

    def __init__(self, regex: re.Pattern[str], negate: bool) -> None:
        self.regex = regex
        self.negate = negate


def _translate(pattern: str) -> str:
    """Translate one gitignore glob (no leading/trailing slash) to regex source."""
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern[i : i + 2] == "**":
                if pattern[i : i + 3] == "**/":
                    out.append("(?:.*/)?")
                    i += 3
                    continue
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            negate_cls = False
            if j < n and pattern[j] == "!":
                negate_cls = True
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape("["))
                i += 1
            else:
                cls = pattern[i + 1 : j]
                if negate_cls:
                    cls = "^" + cls
                out.append(f"[{cls}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def _compile_rule(line: str) -> _Rule | None:
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    negate = False
    if text.startswith("!"):
        negate = True
        text = text[1:].strip()
        if not text:
            return None
    dir_only = text.endswith("/")
    if dir_only:
        text = text[:-1]
    if not text:
        return None
    # A pattern is anchored to the workspace root when it starts with "/" or
    # contains an interior "/" (git semantics). A bare name matches at any depth.
    anchored = text.startswith("/") or "/" in text
    if text.startswith("/"):
        text = text[1:]
    body = _translate(text)
    if anchored:
        source = f"^{body}(?=/|$)"
    else:
        source = f"^(?:.*/)?{body}(?=/|$)"
    try:
        return _Rule(re.compile(source), negate)
    except re.error:
        return None


def _parse(text: str) -> list[_Rule]:
    rules: list[_Rule] = []
    for line in text.splitlines():
        rule = _compile_rule(line)
        if rule is not None:
            rules.append(rule)
    return rules


class IgnoreRules:
    """Loads `.npuignore` from the workspace root; reloads when its mtime changes."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.path = self.root / IGNORE_FILENAME
        self._lock = threading.Lock()
        self._rules: list[_Rule] = []
        self._mtime_ns: int | None = None
        self._loaded = False

    def refresh(self) -> None:
        """Stat `.npuignore` and reload rules if it appeared/changed/disappeared."""
        try:
            st = self.path.stat()
        except OSError:
            with self._lock:
                if self._loaded and self._mtime_ns is not None:
                    self._rules = []
                    self._mtime_ns = None
                self._loaded = True
            return
        with self._lock:
            if self._loaded and self._mtime_ns == st.st_mtime_ns:
                return
            try:
                text = self.path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            self._rules = _parse(text)
            self._mtime_ns = st.st_mtime_ns
            self._loaded = True

    @property
    def rule_count(self) -> int:
        with self._lock:
            return len(self._rules)

    def ignored(self, rel: str) -> bool:
        """True when the last matching rule excludes `rel` (workspace-relative, `/`-separated)."""
        rel = rel.replace("\\", "/")
        while rel.startswith("./"):
            rel = rel[2:]
        if not rel:
            return False
        with self._lock:
            rules = self._rules
        result = False
        for rule in rules:
            if rule.regex.match(rel):
                result = not rule.negate
        return result