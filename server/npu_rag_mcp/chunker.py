"""File chunking and text normalization for FTS5 (stdlib only)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config

_CAMEL_ACRONYM = re.compile(r"(?<=[A-Z])(?=[A-Z][a-z])")
_CAMEL_WORD = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_IDENT = r"[^\W\d][\w$]*"
_QUALIFIED_IDENT = rf"{_IDENT}(?:::{_IDENT})*"

_LINE_SYMBOL_RE = re.compile(
    r"^\s*(?:(?:export|default|public|private|protected|internal|"
    r"static|final|abstract|async|pub(?:\([^)]*\))?|inline|"
    r"virtual|extern|unsafe|override|open|suspend|"
    r"template\s*<[^>]*>)\s+)*"
    r"(?P<kind>def|class|function|func|fn|struct|interface|trait|enum|type|impl|module|"
    r"namespace|object|record|protocol|extension|actor|union|typedef|const|let|var|"
    r"macro_rules!|procedure|sub)(?![A-Za-z0-9_])"
    r"(?P<rest>[^\n]{0,200})",
    re.UNICODE,
)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_OPERATOR_NAME = (
    r"operator\s*(?:\(\)|\[\]|->\*?|<<=?|>>=?|<=>|==|!=|<=|>=|"
    r"[+\-*/%^&|~!<>=,])"
)
_FUNC_NAME = rf"(?:(?:{_IDENT}::)*(?:{_OPERATOR_NAME}|~?{_IDENT}))"
_C_FUNC_LIKE_RE = re.compile(
    rf"^[A-Za-z_~][\w:<>,\s\*&~]*\s+{_FUNC_NAME}\s*\([^;]*$"
)
_NOT_FUNC_RE = re.compile(
    r"^\s*(?:if|for|while|switch|catch|return|else|do|case|sizeof|typeof|delete|new|"
    r"throw|assert|using|typedef|await|yield)\b"
)
_OPERATOR_NAME_RE = re.compile(rf"\b{_OPERATOR_NAME}")

_FUNCTION_KINDS = frozenset(
    {"def", "function", "func", "fn", "procedure", "sub"}
)
_TYPE_KINDS = frozenset(
    {
        "class",
        "struct",
        "interface",
        "trait",
        "enum",
        "protocol",
        "actor",
        "union",
        "record",
        "object",
        "module",
        "namespace",
        "extension",
        "impl",
        "type",
    }
)
_BRACE_LANGS = frozenset(
    {
        "c",
        "cpp",
        "cuda",
        "objc",
        "java",
        "csharp",
        "javascript",
        "typescript",
        "go",
        "rust",
        "kotlin",
        "swift",
        "scala",
        "dart",
        "php",
        "groovy",
        "zig",
    }
)
_C_LIKE_LANGS = frozenset(
    {
        "c",
        "cpp",
        "cuda",
        "objc",
        "java",
        "csharp",
        "javascript",
        "typescript",
        "go",
        "rust",
        "kotlin",
        "swift",
    }
)
_DOT_CHAIN_LANGS = frozenset(
    {
        "python",
        "java",
        "csharp",
        "javascript",
        "typescript",
        "kotlin",
        "swift",
        "scala",
        "dart",
        "php",
        "groovy",
        "go",
        "ruby",
    }
)
_HASH_COMMENT_LANGS = frozenset(
    {
        "python",
        "ruby",
        "perl",
        "r",
        "shell",
        "bash",
        "zsh",
        "fish",
        "powershell",
        "elixir",
        "julia",
    }
)
_MAX_SYMBOL_CHARS = 240
_MAX_CHUNK_SYMBOLS = 3
_CHUNK_SYMBOL_SEP = " | "


@dataclass(frozen=True)
class Chunk:
    start_line: int  # 1-based, inclusive
    end_line: int    # 1-based, inclusive
    symbol: str
    content: str


@dataclass(frozen=True)
class _SymbolDef:
    name: str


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


def _compact_line(line: str, limit: int = 120) -> str:
    return " ".join(line.split())[:limit]


def _skip_angles(text: str) -> str:
    """Skips leading Rust-style generic parameter groups like `<T: Copy>`."""
    text = text.lstrip()
    while text.startswith("<"):
        depth = 0
        for i, ch in enumerate(text):
            if ch == "<":
                depth += 1
            elif ch == ">":
                depth -= 1
                if depth == 0:
                    text = text[i + 1 :].lstrip()
                    break
        else:
            break
    return text


def _function_name(rest: str) -> str | None:
    body = rest.lstrip()
    while body.startswith("*"):
        body = body[1:].lstrip()
    if body.startswith("("):
        # Go method receiver: `func (r *Receiver) Method(...)`.
        depth = 0
        for i, ch in enumerate(body):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    body = body[i + 1 :].lstrip()
                    break
    m = re.match(rf"({_IDENT})\s*(?:\[[^\]]*\]|<[^>]*>)?\s*\(", body)
    if m:
        return m.group(1)
    m = re.match(rf"({_IDENT})", body)
    return m.group(1) if m else None


def _js_decl_name(rest: str) -> str | None:
    m = re.match(rf"\s*({_IDENT})\s*(?::[^=]+)?=\s*(.*)", rest)
    if not m:
        return None
    name, rhs = m.group(1), m.group(2).lstrip()
    if rhs.startswith(("async ", "function", "class", "(")):
        return name
    if re.match(rf"(?:async\s*)?{_IDENT}\s*=>", rhs):
        return name
    if re.match(r"<[^>]*>\s*\(", rhs):
        return name
    return None


def _type_name(kind: str, rest: str) -> str | None:
    body = rest.lstrip()
    if kind == "enum":
        body = re.sub(r"^(?:class|struct)\s+", "", body)
    elif kind == "impl":
        body = _skip_angles(body)
        if " for " in body:
            body = body.split(" for ", 1)[1].lstrip()
    m = re.match(_QUALIFIED_IDENT, body)
    return m.group(0) if m else None


def _mask_angle_groups(text: str) -> str:
    """Masks C++/Rust/TS template arguments so their contents are not parsed."""
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        # Shifts (`<<`, `>>`) are operators, not template delimiters.
        if ch in "<>" and i + 1 < n and text[i + 1] == ch:
            if depth == 0:
                out.append(ch * 2)
            i += 2
            continue
        if ch == "<":
            depth += 1
            out.append(" ")
        elif ch == ">" and depth > 0:
            depth -= 1
            out.append(" ")
        elif depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def _c_like_symbol(line: str, lang: str) -> _SymbolDef | None:
    if lang not in _C_LIKE_LANGS:
        return None
    stripped = line.strip()
    if not stripped or "(" not in stripped:
        return None
    if stripped.endswith(";") or _NOT_FUNC_RE.match(stripped):
        return None
    before = stripped.split("(", 1)[0]
    # Reject calls/initializers/member access that happen to look like
    # `<type> <name>(`: `auto x = foo(`, `std::cout << foo(`, `x->run(`.
    # Operator overload names (`operator=`, `operator->`, `operator<<`) are
    # legitimate definitions and are masked before the check.
    checked = _mask_angle_groups(_OPERATOR_NAME_RE.sub(" ", before))
    if any(tok in checked for tok in ("=", ".", "->", "<<")):
        return None
    if not _C_FUNC_LIKE_RE.match(stripped):
        return None
    m = re.search(rf"({_FUNC_NAME})\s*$", before)
    if m:
        return _SymbolDef("".join(m.group(1).split()))
    return _SymbolDef(_compact_line(stripped))


def _symbol_def(line: str, lang: str) -> _SymbolDef | None:
    m = _LINE_SYMBOL_RE.match(line)
    if m:
        kind = m.group("kind")
        rest = m.group("rest")
        name: str | None = None
        if kind in _FUNCTION_KINDS:
            name = _function_name(rest)
        elif kind in _TYPE_KINDS:
            name = _type_name(kind, rest)
        elif kind == "typedef":
            body = rest.split(";", 1)[0].split("{", 1)[0]
            names = re.findall(_QUALIFIED_IDENT, body)
            name = names[-1] if names else None
        elif kind == "macro_rules!":
            name = _function_name(rest)
        elif kind in ("const", "let", "var"):
            # In JS/TS only function/class-like initializers are symbols;
            # plain local bindings and calls must not pollute the chain.
            if lang not in ("javascript", "typescript"):
                return None
            name = _js_decl_name(rest)
            if not name:
                return None
        if name:
            return _SymbolDef(name[:120])
        return _SymbolDef(_compact_line(line))
    return _c_like_symbol(line, lang)


def _is_symbol_line(line: str, lang: str) -> str | None:
    if lang == "markdown":
        m = _MD_HEADING_RE.match(line)
        if m:
            return m.group(2).strip()[:120]
        return None
    if _symbol_def(line, lang) is None:
        return None
    return _compact_line(line)


def _chain_sep(lang: str) -> str:
    return "." if lang in _DOT_CHAIN_LANGS else "::"


def _indent_width(line: str) -> int:
    expanded = line.expandtabs(8)
    return len(expanded) - len(expanded.lstrip(" "))


def _strip_code(
    line: str,
    lang: str,
    triple: str | None,
    block_comment: bool,
) -> tuple[str, str | None, bool]:
    """Removes comments/string literals while carrying multiline state.

    Returns (code_only_text, triple_quote_state, block_comment_state). Braces or
    brackets left in code_only_text are real code delimiters.
    """
    out: list[str] = []
    i = 0
    n = len(line)
    hash_comments = lang in _HASH_COMMENT_LANGS
    rust = lang == "rust"
    while i < n:
        ch = line[i]
        if block_comment:
            end = line.find("*/", i)
            if end == -1:
                return "".join(out), triple, True
            i = end + 2
            block_comment = False
            continue
        if triple:
            end = line.find(triple, i)
            if end == -1:
                return "".join(out), triple, False
            i = end + 3
            triple = None
            continue
        if hash_comments and ch == "#":
            break
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch == "/" and i + 1 < n and line[i + 1] == "*":
            block_comment = True
            i += 2
            continue
        if ch in ("'", '"') and line.startswith(ch * 3, i):
            triple = ch * 3
            i += 3
            continue
        if ch == "'" and rust:
            # Rust lifetime (`'a`) is code; a char literal (`'x'`, `'\\n'`) is not.
            if i + 1 < n and line[i + 1] == "\\":
                end = line.find("'", i + 2)
                if end != -1:
                    i = end + 1
                    continue
            elif i + 2 < n and line[i + 2] == "'":
                i += 3
                continue
            out.append(ch)
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out), triple, block_comment


def _delimiter_delta(clean: str, chars: str) -> int:
    if chars == "{}":
        return clean.count("{") - clean.count("}")
    opens = sum(1 for ch in clean if ch in "([{")
    closes = sum(1 for ch in clean if ch in ")]}")
    return opens - closes


def _paren_delta(clean: str) -> int:
    opens = sum(1 for ch in clean if ch in "([")
    closes = sum(1 for ch in clean if ch in ")]")
    return opens - closes


def _annotate_symbols(lines: list[str], lang: str) -> tuple[list[str], list[bool]]:
    """Computes full symbol hierarchy for every line and marks symbol starts."""
    n = len(lines)
    symbols = [""] * n
    is_symbol = [False] * n
    if lang == "markdown":
        stack: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            m = _MD_HEADING_RE.match(line)
            if m:
                level = len(m.group(1))
                title = m.group(2).strip()[:120]
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                is_symbol[i] = True
            symbols[i] = " > ".join(title for _, title in stack)[:_MAX_SYMBOL_CHARS]
        return symbols, is_symbol

    sep = _chain_sep(lang)
    if lang in _BRACE_LANGS:
        stack: list[list[object]] = []  # [decl_depth, name, has_body]
        depth = 0
        paren_depth = 0
        triple: str | None = None
        block_comment = False
        for i, line in enumerate(lines):
            clean, triple, block_comment = _strip_code(
                line, lang, triple, block_comment
            )
            sdef = (
                _symbol_def(line, lang)
                if clean.strip() and paren_depth <= 0
                else None
            )
            while stack:
                base = int(stack[-1][0])
                has_body = bool(stack[-1][2])
                if depth < base or (has_body and depth <= base) or (
                    not has_body and sdef is not None and depth <= base
                ):
                    stack.pop()
                else:
                    break
            if sdef is not None:
                names = [str(entry[1]) for entry in stack] + [sdef.name]
                symbols[i] = sep.join(names)[:_MAX_SYMBOL_CHARS]
                is_symbol[i] = True
                if not line.strip().endswith(";"):
                    stack.append([depth, sdef.name, False])
            elif stack:
                symbols[i] = sep.join(str(entry[1]) for entry in stack)[
                    :_MAX_SYMBOL_CHARS
                ]
            delta = _delimiter_delta(clean, "{}")
            depth = max(0, depth + delta)
            paren_depth = max(0, paren_depth + _paren_delta(clean))
            if stack and not stack[-1][2]:
                base = int(stack[-1][0])
                if depth > base or ("{" in clean and depth == base):
                    stack[-1][2] = True
        return symbols, is_symbol

    stack_indent: list[tuple[int, str]] = []
    paren_depth = 0
    triple = None
    block_comment = False
    for i, line in enumerate(lines):
        clean, triple, block_comment = _strip_code(
            line, lang, triple, block_comment
        )
        if not clean.strip():
            if stack_indent:
                symbols[i] = sep.join(name for _, name in stack_indent)[
                    :_MAX_SYMBOL_CHARS
                ]
            continue
        sdef = _symbol_def(line, lang)
        indent = _indent_width(line)
        if paren_depth <= 0:
            while stack_indent and stack_indent[-1][0] >= indent:
                stack_indent.pop()
        if sdef is not None and paren_depth <= 0:
            names = [name for _, name in stack_indent] + [sdef.name]
            symbols[i] = sep.join(names)[:_MAX_SYMBOL_CHARS]
            is_symbol[i] = True
            stack_indent.append((indent, sdef.name))
        elif stack_indent:
            symbols[i] = sep.join(name for _, name in stack_indent)[
                :_MAX_SYMBOL_CHARS
            ]
        delta = _delimiter_delta(clean, "()[]{}")
        paren_depth = max(0, paren_depth + delta)
    return symbols, is_symbol


def _is_block_end_line(line: str) -> bool:
    return line.strip() in ("}", "};", "})", "});", "end", "end;")


def _is_child_symbol(child: str, parent: str, lang: str) -> bool:
    if lang == "markdown":
        return child.startswith(parent + " > ")
    return child.startswith(parent + _chain_sep(lang))


def _chunk_symbol_text(
    line_symbols: list[str],
    line_is_symbol: list[bool],
    start: int,
    end: int,
    lang: str,
) -> str:
    """Builds a compact `start_chain | new symbol | ...` header for a chunk."""
    top_level: list[str] = []
    for i in range(start, end):
        if not line_is_symbol[i]:
            continue
        sym = line_symbols[i]
        if not sym:
            continue
        if any(_is_child_symbol(sym, parent, lang) for parent in top_level):
            continue
        top_level.append(sym)

    parts: list[str] = []
    candidates = ([line_symbols[start]] if line_symbols[start] else []) + top_level
    for raw in candidates:
        part = raw[:_MAX_SYMBOL_CHARS]
        if not part or part in parts:
            continue
        if len(parts) >= _MAX_CHUNK_SYMBOLS:
            break
        if parts and len(_CHUNK_SYMBOL_SEP.join(parts + [part])) > _MAX_SYMBOL_CHARS:
            break
        parts.append(part)
    return _CHUNK_SYMBOL_SEP.join(parts)


def outline_symbols(text: str, lang: str = "text") -> list[dict[str, object]]:
    """Return a compact symbol outline (line ranges + full chain + declaration).

    Uses the same symbol detection as chunking; nested symbols are included and
    each symbol's range ends before the next non-child symbol.
    """
    lines = text.splitlines()
    if not lines:
        return []
    symbols, is_symbol = _annotate_symbols(lines, lang)
    entries: list[tuple[int, str]] = []
    for i, flag in enumerate(is_symbol):
        if flag and symbols[i]:
            entries.append((i + 1, symbols[i]))
    out: list[dict[str, object]] = []
    for idx, (line_no, sym) in enumerate(entries):
        end_line = len(lines)
        for nxt_line, nxt_sym in entries[idx + 1 :]:
            if not _is_child_symbol(nxt_sym, sym, lang):
                end_line = max(line_no, nxt_line - 1)
                break
        out.append(
            {
                "line": line_no,
                "end_line": end_line,
                "symbol": sym,
                "text": _compact_line(lines[line_no - 1], 160),
            }
        )
    return out


def chunk_text(
    text: str,
    lang: str = "text",
    max_lines: int = config.CHUNK_LINES,
    overlap: int = config.OVERLAP_LINES,
    min_lines: int = config.MIN_CHUNK_LINES,
) -> list[Chunk]:
    """Split text into overlapping line windows, breaking on structural boundaries.

    Chunks carry the full enclosing symbol chain (e.g. ``Class.method`` for
    Python or ``ns::Class::Method`` for C++/Rust) so chunks in the middle of a
    long function keep their type/namespace context.
    """
    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return []
    max_lines = max(1, max_lines)
    overlap = max(0, min(overlap, max_lines - 1))

    line_symbols, line_is_symbol = _annotate_symbols(lines, lang)

    chunks: list[Chunk] = []
    start = 0
    while start < n:
        end = min(start + max_lines, n)
        if end < n:
            # Prefer a symbol boundary or blank line near the limit; a closing
            # block line (`}` / `end`) is also a natural break point.
            lookback_floor = max(start + max(min_lines, max_lines // 2), end - 20)
            for i in range(end, lookback_floor, -1):
                if i >= n:
                    continue
                if not lines[i].strip() or line_is_symbol[i]:
                    end = i
                    break
                if i < end and _is_block_end_line(lines[i]):
                    end = i + 1
                    break
        if end >= n:
            end = n
        content = "\n".join(lines[start:end])
        if content.strip():
            symbol = _chunk_symbol_text(
                line_symbols, line_is_symbol, start, end, lang
            )
            chunks.append(
                Chunk(start_line=start + 1, end_line=end, symbol=symbol, content=content)
            )
        if end >= n:
            break
        next_start = end - overlap
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks
