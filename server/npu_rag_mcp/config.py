"""Configuration and paths for npu-rag-mcp (stdlib only)."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

SERVER_NAME = "npu-rag-mcp"
SERVER_VERSION = "0.3.0"

# Repository root (server/npu_rag_mcp/config.py -> parents[2]).
REPO_ROOT = Path(__file__).resolve().parents[2]

# Chunking
CHUNK_LINES = 80
OVERLAP_LINES = 15
MIN_CHUNK_LINES = 20
MAX_FILE_BYTES = 1_000_000

# Search
DEFAULT_K = 8
MAX_K = 20
MAX_TERMS = 12
SNIPPET_MAX_LINES = 24
SNIPPET_MAX_CHARS = 1400
# Stage 3.1: rag_search parameter limits.
SEARCH_MODES = ("hybrid", "lexical", "semantic")
MAX_CHARS_LIMIT = 8000  # upper bound for the rag_search max_chars override
# Stage 3.2: diversity cap — max chunks of one file in the final ranking.
DIVERSITY_MAX_PER_FILE = 3
# Stage 3.3: rag_read limits (the byte limit applies to the returned line range).
READ_MIN_BYTES = 1024


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


READ_MAX_BYTES = _env_int("NPU_RAG_READ_MAX_BYTES", 1_000_000, READ_MIN_BYTES, 50_000_000)
# Initial index build wait for the first search (seconds).
INITIAL_WAIT_SECONDS = float(os.environ.get("NPU_RAG_WAIT_SECONDS", "8"))

# Directory names never indexed, even if tracked by git.
SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", ".idea", ".vscode", ".vs",
    "node_modules", "bower_components",
    "build", "build-dl", "build-dl-avx512", "out", "dist", "target",
    "bin", "obj", "cmake-build-debug", "cmake-build-release",
    "venv", ".venv", "env", ".env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".tox", ".nox", ".next", ".nuxt",
    ".cache", ".gradle", ".dart_tool", "Pods", "DerivedData",
    "site-packages", "third_party",
})

# Files never indexed (by exact name).
SKIP_FILES = frozenset({
    "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml",
    "bun.lockb", "Cargo.lock", "poetry.lock", "Pipfile.lock", "composer.lock",
    "go.sum", "Gemfile.lock",
})

# Binary / non-text extensions never indexed.
BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".svgz", ".tif", ".tiff",
    ".mp3", ".mp4", ".wav", ".ogg", ".flac", ".avi", ".mkv", ".mov", ".webm",
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".zst",
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".exe", ".dll", ".so", ".dylib", ".lib", ".a", ".o", ".obj", ".pyc", ".pyo",
    ".class", ".jar", ".war", ".pdb", ".ilk", ".exp",
    ".gguf", ".ggml", ".bin", ".safetensors", ".onnx", ".pt", ".pth", ".ckpt",
    ".xclbin", ".pdi", ".elf", ".xsa", ".dat",
    ".woff", ".woff2", ".ttf", ".otf", ".eot",
    ".db", ".sqlite", ".sqlite3", ".npy", ".npz", ".parquet", ".arrow",
    ".min.js", ".min.css", ".map",
})

LANG_BY_EXT = {
    ".py": "python", ".pyi": "python", ".pyw": "python",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp", ".inl": "cpp",
    ".cu": "cuda", ".cuh": "cuda",
    ".java": "java", ".kt": "kotlin", ".kts": "kotlin", ".scala": "scala",
    ".cs": "csharp", ".fs": "fsharp", ".vb": "vb",
    ".go": "go", ".rs": "rust", ".zig": "zig", ".nim": "nim",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".swift": "swift", ".m": "objc", ".mm": "objc",
    ".rb": "ruby", ".php": "php", ".lua": "lua", ".pl": "perl", ".r": "r",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell", ".fish": "shell",
    ".ps1": "powershell", ".psm1": "powershell", ".cmd": "batch", ".bat": "batch",
    ".sql": "sql", ".graphql": "graphql", ".proto": "protobuf", ".thrift": "thrift",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "scss", ".sass": "sass", ".less": "less",
    ".vue": "vue", ".svelte": "svelte", ".astro": "astro",
    ".xml": "xml", ".json": "json", ".jsonc": "jsonc", ".json5": "json5",
    ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini", ".cfg": "ini", ".conf": "conf",
    ".properties": "properties", ".gradle": "gradle", ".cmake": "cmake", ".mk": "makefile",
    ".md": "markdown", ".mdx": "markdown", ".rst": "rst", ".adoc": "asciidoc", ".txt": "text",
    ".tex": "latex", ".dockerfile": "dockerfile", ".tf": "terraform", ".hcl": "hcl",
    ".ex": "elixir", ".exs": "elixir", ".erl": "erlang", ".hs": "haskell", ".ml": "ocaml",
    ".clj": "clojure", ".cljs": "clojure", ".dart": "dart", ".groovy": "groovy",
}

SPECIAL_LANG_BY_NAME = {
    "dockerfile": "dockerfile", "makefile": "makefile", "cmakelists.txt": "cmake",
    "justfile": "just", "rakefile": "ruby", "gemfile": "ruby", "vagrantfile": "ruby",
    ".gitignore": "text", ".gitattributes": "text", ".editorconfig": "ini",
    ".env": "properties", ".dockerignore": "text",
}


def is_refused_workspace_root(root: Path) -> bool:
    """True for the user's home directory or a drive/filesystem root."""
    try:
        resolved = Path(root).expanduser().resolve()
    except Exception:  # noqa: BLE001
        return True
    return resolved == Path.home().resolve() or resolved.parent == resolved


def workspace_root() -> Path:
    """Workspace root: env override or current working directory (set by OpenCode).

    Refuses the user's home directory and drive/filesystem roots: OpenCode may
    start the MCP server from the home folder, and indexing all of it creates a
    huge useless index (400k+ files, >10 GB).
    """
    raw = os.environ.get("NPU_RAG_WORKSPACE") or os.getcwd()
    root = Path(raw).expanduser().resolve()
    if is_refused_workspace_root(root):
        raise RuntimeError(
            f"refusing to use {root} as RAG workspace (home/drive root); "
            "open a project directory or set NPU_RAG_WORKSPACE"
        )
    return root


def data_home() -> Path:
    """Where indexes live (outside the repository)."""
    raw = os.environ.get("NPU_RAG_HOME")
    if raw:
        return Path(raw).expanduser().resolve()
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "npu-rag"
    return Path.home() / ".local" / "share" / "npu-rag"


def workspace_key(root: Path) -> str:
    norm = os.path.normcase(str(root))
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


def index_dir(root: Path) -> Path:
    return data_home() / "indexes" / workspace_key(root)


def db_path(root: Path) -> Path:
    return index_dir(root) / "index.sqlite"


def vectors_path(root: Path) -> Path:
    return index_dir(root) / "vectors.bin"


# --- Phase 2.4: embeddings / npu-encoder daemon (read env lazily) -----------

def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def embed_enabled() -> bool:
    return _env_bool("NPU_RAG_EMBED", True)


def engine_url() -> str:
    return os.environ.get("NPU_RAG_ENGINE_URL", "http://127.0.0.1:17653").rstrip("/")


def engine_autostart() -> bool:
    return _env_bool("NPU_RAG_ENGINE_AUTOSTART", True)


def engine_start_timeout() -> float:
    return float(os.environ.get("NPU_RAG_ENGINE_START_TIMEOUT", "30"))


def engine_http_timeout() -> float:
    return float(os.environ.get("NPU_RAG_ENGINE_HTTP_TIMEOUT", "300"))


def engine_search_timeout() -> float:
    return float(os.environ.get("NPU_RAG_ENGINE_SEARCH_TIMEOUT", "60"))


def engine_quick_timeout() -> float:
    return float(os.environ.get("NPU_RAG_ENGINE_QUICK_TIMEOUT", "0.4"))


def engine_retry_seconds() -> float:
    return float(os.environ.get("NPU_RAG_EMBED_RETRY_SECONDS", "5"))


def embed_model_key() -> str:
    return os.environ.get("NPU_RAG_EMBED_MODEL", "qwen3-embedding-0.6b")


def embed_max_tokens() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_EMBED_MAX_TOKENS", "512"))
    except ValueError:
        v = 512
    return max(16, min(512, v))


def embed_batch_tokens() -> int:
    """Max total tokens sent in one POST /embed during background indexing."""
    try:
        v = int(os.environ.get("NPU_RAG_EMBED_BATCH_TOKENS", "2048"))
    except ValueError:
        v = 2048
    return max(32, min(8192, v))


def embed_batch_chunks() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_EMBED_BATCH_CHUNKS", "16"))
    except ValueError:
        v = 16
    return max(1, min(64, v))


def engine_exe() -> Path:
    raw = os.environ.get("NPU_RAG_ENGINE_EXE")
    return Path(raw) if raw else REPO_ROOT / "engine" / "build" / "win" / "Release" / "npu-encoder.exe"


def kernels_dir() -> Path:
    raw = os.environ.get("NPU_RAG_KERNELS_DIR")
    return Path(raw) if raw else REPO_ROOT / "engine" / "build" / "kernels"


def engine_lock_path() -> Path:
    return data_home() / "engine.lock"


def engine_log_path() -> Path:
    return data_home() / "engine.log"


def tokenizer_helper_path() -> Path:
    return REPO_ROOT / "server" / "tokenizer_helper.py"


def tokenizer_python() -> Path:
    """Python with `tokenizers` installed (fastflow); override via env."""
    raw = os.environ.get("NPU_RAG_TOKENIZER_PYTHON")
    if raw:
        return Path(raw)
    home = Path.home()
    for rel in ("fastflow/Scripts/python.exe", "fastflow/bin/python"):
        cand = home / rel
        if cand.exists():
            return cand
    return Path(sys.executable)


def resolve_model_key(raw: str | None) -> str | None:
    """Canonical model key from a key/alias/display name, or None."""
    if not raw:
        return None
    s = raw.strip()
    key = MODEL_ALIASES.get(s.lower()) or MODEL_ALIASES.get(s)
    if key:
        return key
    if s in MODEL_KEY_BY_NAME:
        return MODEL_KEY_BY_NAME[s]
    return None


def model_spec(key_or_name: str | None) -> dict[str, object] | None:
    key = resolve_model_key(key_or_name)
    if not key:
        return None
    return MODEL_SPECS.get(key)


# Model registry: canonical key -> metadata. `dir` is relative to REPO_ROOT.
MODEL_SPECS = {
    "qwen3-embedding-0.6b": {
        "name": "Qwen3-Embedding-0.6B",
        "dir": "models/Qwen3-Embedding-0.6B",
        "dim": 1024,
        "max_pos": 512,
        "kind": "qwen3",
        "query_prefix": (
            "Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
            "Query:"
        ),
        "doc_prefix": "",
    },
    "e5-small": {
        "name": "multilingual-e5-small",
        "dir": "models/multilingual-e5-small",
        "dim": 384,
        "max_pos": 512,
        "kind": "e5",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
    },
}

MODEL_ALIASES = {
    "qwen3": "qwen3-embedding-0.6b",
    "qwen3-embedding-0.6b": "qwen3-embedding-0.6b",
    "qwen3-embedding-0.6b-1024": "qwen3-embedding-0.6b",
    "e5": "e5-small",
    "e5-small": "e5-small",
    "multilingual-e5-small": "e5-small",
}

MODEL_KEY_BY_NAME = {v["name"]: k for k, v in MODEL_SPECS.items()}

# Hybrid search / RRF / rerank.
RRF_K = 60
HYBRID_CAND_MIN = 32
HYBRID_CAND_MAX = 100
VECTOR_SEARCH_MAX_K = 256
SIDECAR_REFRESH_SECONDS = 0.5
MAX_EXTRA_WORKSPACES = 8

# Reranker (Stage 2.5): Qwen3-Reranker-0.6B, yes/no logits at the last token.
RERANK_DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
RERANK_TOP = 20
RERANK_MAX_TOKENS = 512


def rerank_enabled() -> bool:
    return _env_bool("NPU_RAG_RERANK", True)


def reranker_model_key() -> str:
    return os.environ.get("NPU_RAG_RERANK_MODEL", "qwen3-reranker-0.6b")


def reranker_model_name() -> str:
    spec = reranker_model_spec(reranker_model_key())
    return str(spec["name"]) if spec else "Qwen3-Reranker-0.6B"


def reranker_dir() -> Path:
    """Reranker model directory: NPU_RAG_RERANKER_DIR or registry dir."""
    raw = os.environ.get("NPU_RAG_RERANKER_DIR")
    if raw:
        return Path(raw)
    key = reranker_model_key()
    spec = reranker_model_spec(key)
    if spec is None:
        return REPO_ROOT / "models" / "Qwen3-Reranker-0.6B"
    return REPO_ROOT / str(spec["dir"])


def reranker_dir_explicit() -> bool:
    return bool(os.environ.get("NPU_RAG_RERANKER_DIR"))


def rerank_top() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_RERANK_TOP", str(RERANK_TOP)))
    except ValueError:
        v = RERANK_TOP
    return max(1, min(50, v))


def rerank_max_tokens() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_RERANK_MAX_TOKENS", str(RERANK_MAX_TOKENS)))
    except ValueError:
        v = RERANK_MAX_TOKENS
    return max(64, min(512, v))


def rerank_timeout() -> float:
    return float(os.environ.get("NPU_RAG_RERANK_TIMEOUT", "120"))


def rerank_instruction() -> str:
    raw = os.environ.get("NPU_RAG_RERANK_INSTRUCTION")
    return raw if raw else RERANK_DEFAULT_INSTRUCTION


def rerank_cache_enabled() -> bool:
    """Persistent per-pair score cache in index.sqlite (query+doc+model keyed)."""
    return _env_bool("NPU_RAG_RERANK_CACHE", True)


def rerank_cache_max_entries() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_RERANK_CACHE_MAX", "10000"))
    except ValueError:
        v = 10000
    return max(100, min(1_000_000, v))


def rerank_batch_size() -> int:
    """Candidates per /rerank request; 0 keeps the old all-pairs request."""
    try:
        v = int(os.environ.get("NPU_RAG_RERANK_BATCH", "8"))
    except ValueError:
        v = 8
    return max(0, min(50, v))


def rerank_early_exit() -> bool:
    return _env_bool("NPU_RAG_RERANK_EARLY_EXIT", True)


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except ValueError:
        return default


def rerank_early_min_score() -> float:
    return max(0.0, min(1.0, _env_float("NPU_RAG_RERANK_EARLY_MIN_SCORE", 0.80)))


def rerank_early_margin() -> float:
    return max(0.0, min(1.0, _env_float("NPU_RAG_RERANK_EARLY_MARGIN", 0.30)))


def rerank_bucket_pack() -> bool:
    """Trim pairs just over 256 tokens so two of them share one M=512 pass."""
    return _env_bool("NPU_RAG_RERANK_BUCKET", True)


def rerank_bucket_slack() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_RERANK_BUCKET_SLACK", "32"))
    except ValueError:
        v = 32
    return max(0, min(128, v))


# --- live pre-search reindex of changed files ---------------------------------


def live_reindex_enabled() -> bool:
    return _env_bool("NPU_RAG_LIVE_REINDEX", True)


def live_reindex_timeout_ms() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_GIT_STATUS_TIMEOUT_MS", "80"))
    except ValueError:
        v = 80
    return max(5, min(2000, v))


def live_reindex_cooldown() -> float:
    return max(0.0, min(30.0, _env_float("NPU_RAG_LIVE_REINDEX_COOLDOWN", 0.5)))


def live_reindex_max_sync_files() -> int:
    try:
        v = int(os.environ.get("NPU_RAG_LIVE_REINDEX_MAX_FILES", "3"))
    except ValueError:
        v = 3
    return max(1, min(20, v))


# Reranker model registry (separate from embedding MODEL_SPECS so it can never
# be selected as the embedding model).
RERANKER_SPECS = {
    "qwen3-reranker-0.6b": {
        "name": "Qwen3-Reranker-0.6B",
        "dir": "models/Qwen3-Reranker-0.6B",
        "max_pos": 512,
        "kind": "qwen3-reranker",
        "true_token_id": 9693,
        "false_token_id": 2152,
    },
}

RERANKER_ALIASES = {
    "qwen3-reranker-0.6b": "qwen3-reranker-0.6b",
    "qwen3-reranker": "qwen3-reranker-0.6b",
    "qwen3reranker": "qwen3-reranker-0.6b",
}

RERANKER_KEY_BY_NAME = {v["name"]: k for k, v in RERANKER_SPECS.items()}


def resolve_reranker_key(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    key = RERANKER_ALIASES.get(s.lower()) or RERANKER_ALIASES.get(s)
    if key:
        return key
    if s in RERANKER_KEY_BY_NAME:
        return RERANKER_KEY_BY_NAME[s]
    return None


def reranker_model_spec(key_or_name: str | None) -> dict[str, object] | None:
    key = resolve_reranker_key(key_or_name)
    if not key:
        return None
    return RERANKER_SPECS.get(key)
