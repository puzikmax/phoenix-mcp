"""Related chunks: same-file neighbors + similar indexed chunks."""

from __future__ import annotations

from typing import Any

from . import config
from .search import _snippet, query_terms, rrf_fuse
from .store import Store

DEFAULT_RELATED_K = 6
MAX_RELATED_K = 20
DEFAULT_NEIGHBORS = 2
MAX_NEIGHBORS = 10


def _find_seed_index(chunks: list[dict[str, Any]], line: int | None) -> int:
    if line is None:
        return 0
    for i, c in enumerate(chunks):
        if int(c["start_line"]) <= line <= int(c["end_line"]):
            return i

    def distance(c: dict[str, Any]) -> int:
        start = int(c["start_line"])
        end = int(c["end_line"])
        if line < start:
            return start - line
        if line > end:
            return line - end
        return 0

    return min(range(len(chunks)), key=lambda i: (distance(chunks[i]), i))


def _neighbors(
    chunks: list[dict[str, Any]], idx: int, count: int
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    lo = max(0, idx - count)
    hi = min(len(chunks), idx + count + 1)
    return [c for j, c in enumerate(chunks) if lo <= j < hi and j != idx]


def _similar_results(
    store: Store,
    query_text: str,
    terms: list[str],
    *,
    k: int,
    embedder: Any,
    mode: str,
) -> tuple[list[dict[str, Any]], str, str]:
    cand_k = min(config.HYBRID_CAND_MAX, max(k * 4, 20))
    bm25_results: list[dict[str, Any]] = []
    if mode != "semantic" and terms:
        bm25_results = store.search_bm25(terms, k=cand_k, match="or")
    vec_hits: list[dict[str, Any]] = []
    vec_ok = False
    if mode != "lexical" and embedder is not None and query_text:
        try:
            vec = embedder.search_vectors(query_text[:4000], k=cand_k)
        except Exception as exc:  # noqa: BLE001 - related must degrade to BM25
            vec = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if isinstance(vec, dict) and vec.get("ok"):
            vec_hits = list(vec.get("hits") or [])
            vec_ok = True
    if vec_ok:
        fused = rrf_fuse(bm25_results, vec_hits, cand_k)
        missing = [int(e["id"]) for e in fused if e.get("bm25_result") is None]
        rows = store.get_chunks_by_ids(missing) if missing else {}
        out: list[dict[str, Any]] = []
        for e in fused:
            base = e.get("bm25_result") or rows.get(int(e["id"]))
            if base is None:
                continue
            r = dict(base)
            r["score"] = float(e.get("score") or 0.0)
            r["bm25_rank"] = e.get("bm25_rank")
            r["vector_rank"] = e.get("vector_rank")
            r["vector_score"] = e.get("vector_score")
            out.append(r)
        label = "hybrid RRF" if bm25_results else "vector"
        return out, label, ""
    if mode == "semantic":
        if not bm25_results and terms:
            bm25_results = store.search_bm25(terms, k=cand_k, match="or")
        return (
            [
                dict(r, bm25_rank=i + 1)
                for i, r in enumerate(bm25_results)
            ],
            "BM25 fallback",
            "semantic mode: vector search unavailable, fell back to BM25",
        )
    return (
        [dict(r, bm25_rank=i + 1) for i, r in enumerate(bm25_results)],
        "BM25",
        "",
    )


def related_text(
    store: Store,
    rel_path: str,
    *,
    line: int | None = None,
    k: int = DEFAULT_RELATED_K,
    neighbors: int = DEFAULT_NEIGHBORS,
    embedder: Any = None,
    mode: str = "hybrid",
    max_chars: int | None = None,
) -> str:
    chunks = store.chunks_for_path(rel_path)
    if not chunks:
        return (
            f"rag_related: no indexed chunks for {rel_path} "
            "(run rag_index first or check the path)."
        )
    idx = _find_seed_index(chunks, line)
    seed = chunks[idx]
    neighbor_list = _neighbors(chunks, idx, int(neighbors))
    exclude_ids = {int(seed["id"])} | {int(c["id"]) for c in neighbor_list}
    query_text = (
        (str(seed.get("symbol") or "") + "\n" + str(seed.get("content") or "")).strip()
    )
    terms = query_terms(query_text)
    similar_raw, label, note = _similar_results(
        store,
        query_text,
        terms,
        k=k,
        embedder=embedder,
        mode=mode,
    )
    similar: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    for r in similar_raw:
        if int(r.get("id", -1)) in exclude_ids:
            continue
        key = (
            str(r.get("path") or ""),
            int(r.get("start_line") or 0),
            int(r.get("end_line") or 0),
        )
        if key in seen_keys:
            continue
        seen_keys.add(key)
        similar.append(r)
        if len(similar) >= max(1, int(k)):
            break

    limit = config.SNIPPET_MAX_CHARS if max_chars is None else int(max_chars)
    header = (
        f"rag_related {rel_path}:{int(seed['start_line'])}-{int(seed['end_line'])}"
        + (f" (line {line})" if line is not None else "")
        + f" · chunk {idx + 1}/{len(chunks)}"
        + (f" · symbol {seed['symbol']}" if seed.get("symbol") else "")
        + f" · {len(neighbor_list)} neighbor(s) · {len(similar)} similar ({label})"
    )
    out = [header]
    if note:
        out.append(f"note: {note}")
    out.append("")
    out.append(
        f"source {rel_path}:{int(seed['start_line'])}-{int(seed['end_line'])}:"
    )
    source_snip = _snippet(str(seed.get("content") or ""), [], config.SNIPPET_MAX_LINES, limit)
    out.extend("   " + ln for ln in source_snip.splitlines())
    if neighbor_list:
        out.append("")
        out.append(f"neighbors ({len(neighbor_list)}):")
        for i, c in enumerate(neighbor_list, 1):
            sym = f" · {c['symbol']}" if c.get("symbol") else ""
            out.append("")
            out.append(
                f"{i}. {c['path']}:{int(c['start_line'])}-{int(c['end_line'])}{sym}"
            )
            snip = _snippet(
                str(c.get("content") or ""), [], config.SNIPPET_MAX_LINES, limit
            )
            out.extend("   " + ln for ln in snip.splitlines())
    if similar:
        out.append("")
        out.append(f"similar ({len(similar)} · {label}):")
        for i, r in enumerate(similar, 1):
            sym = f" · {r['symbol']}" if r.get("symbol") else ""
            tags: list[str] = []
            if r.get("bm25_rank"):
                tags.append(f"bm25 #{r['bm25_rank']}")
            if r.get("vector_rank"):
                tags.append(
                    f"vec {float(r.get('vector_score') or 0.0):.3f} #{r['vector_rank']}"
                )
            tag = f" ({' + '.join(tags)})" if tags else ""
            out.append("")
            out.append(
                f"{i}. {r['path']}:{int(r['start_line'])}-{int(r['end_line'])}  "
                f"score={float(r.get('score') or 0.0):.4f}{tag}{sym}"
            )
            snip = _snippet(
                str(r.get("content") or ""), terms, config.SNIPPET_MAX_LINES, limit
            )
            out.extend("   " + ln for ln in snip.splitlines())
    return "\n".join(out)
