"""File chunking and text normalization for FTS5 (stdlib only)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config

_CAMEL_ACRONYM = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_CAMEL_WORD = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_LINE_SYMBOL_RE = re.compile(
    r"^\s*(?:export\s+|default\s+|public\s+|private\s+|protected\s+|internal\s+|"
    r"static\s+|final\s+|abstract\s+|async\s+|pub(?:\([^)]*\))?\s+|inline\s+|"
    r"virtual\s+|extern\s+|unsafe\s+|override\s+|open\s+|suspend\s+|"
    r"template\s*<[^>]*>\s*)*"
    r"(?:def|class|function|func|fn|struct|interface|trait|enum|type|impl|module|"
    r"namespace|object|record|protocol|extension|actor|union|typedef|const|let|var|"
    r"macro_rules!|procedure|sub)\b[^\n]{0,120}",
    re.UNICODE,
)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_C_FUNC_LIKE_RE = re.compile(r"^[A-Za-z_~][\w:<>,\s\*&~]*\s+[A-Za-z_~][\w:~]*\s*\([^;]*$")
_NOT_FUNC_RE = re.compile(r"^\s*(?:if|for|while|switch|catch|return|else|do|case|sizeof|typeof|delete|new)\b")


@dataclass(frozen=True)
class Chunk:
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    symbol: str
    content: str


def language_for(path: str | Path) -> str:
    p = Path(path)
    name = p.name.lower()
    if name in config.SPECIAL_LANG_BY_NAME:
        return config.SPECIAL_LANG_BY_NAME[name]
    suffix = p.suffix.lower()
    if suffix in config.LANG_BY_EXT:
        return config.LANG_BY_EXT[suffix]
    if name.startswith("dockerfile"):
        return "dockerfile"
    return "text"


def normalize_text(text: str) -> str:
    """Split camelCase / acronym boundaries so FTS can match identifier parts.

    snake_case and kebab-case are already split by the unicode61 tokenizer.
    """
    text = _CAMEL_ACRONYM.sub(" ", text)
    text = _CAMEL_WORD.sub(" ", text)
    return text


def extract_terms(text: str) -> list[str]:
    """Normalize a query/text into lowercase FTS terms (deduped, order kept)."""
    terms: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall(normalize_text(text)):
        tok = tok.lower()
        if len(tok) < 2 and tok not in ("c", "r"):
            continue
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms


def _is_symbol_line(line: str, lang: str) -> str | None:
    if lang == "markdown":
        m = _MD_HEADING_RE.match(line)
        if m:
            return m.group(2).strip()[:120]
        return None
    m = _LINE_SYMBOL_RE.match(line)
    if m:
        return " ".join(line.split())[:120]
    if lang in ("c", "cpp", "cuda", "objc", "java", "csharp", "javascript", "typescript", "go", "rust", "kotlin", "swift"):
        if line[:1] and not line[0].isspace() and "(" in line and not _NOT_FUNC_RE.match(line) and not line.rstrip().endswith(";"):
            if _C_FUNC_LIKE_RE.match(line):
                return " ".join(line.split())[:120]
    return None


def chunk_text(
    text: str,
    lang: str = "text",
    max_lines: int = config.CHUNK_LINES,
    overlap: int = config.OVERLAP_LINES,
    min_lines: int = config.MIN_CHUNK_LINES,
) -> list[Chunk]:
    """Split text into overlapping line windows, trying to break on boundaries."""
    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return []
    max_lines = max(1, max_lines)
    overlap = max(0, min(overlap, max_lines - 1))

    # Nearest symbol definition at or before each line.
    sym_at: list[str] = [""] * n
    current = ""
    for i, line in enumerate(lines):
        sym = _is_symbol_line(line, lang)
        if sym:
            current = sym
        sym_at[i] = current

    chunks: list[Chunk] = []
    start = 0
    while start < n:
        end = min(start + max_lines, n)
        if end < n:
            # Try to end the chunk on a blank line or a symbol boundary.
            lookback_floor = max(start + max(min_lines, max_lines // 2), end - 20)
            for i in range(end, lookback_floor, -1):
                if i < n and (not lines[i].strip() or _is_symbol_line(lines[i], lang)):
                    end = i
                    break
        if end >= n:
            end = n
        content = "\n".join(lines[start:end])
        if content.strip():
            symbol = sym_at[start]
            if not symbol:
                # No definition before the chunk start: use the first symbol inside it.
                for i in range(start, end):
                    sym = _is_symbol_line(lines[i], lang)
                    if sym:
                        symbol = sym
                        break
            chunks.append(Chunk(start_line=start + 1, end_line=end, symbol=symbol, content=content))
        if end >= n:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks
