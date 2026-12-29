"""Query handling and result formatting: BM25 + vector RRF + rerank."""

from __future__ import annotations

import math
import time
from typing import Any

from . import config
from .chunker import extract_terms
from .embeddings import chunk_rerank_text
from .indexer import Indexer
from .store import Store

_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does for from had has have how
    i if in into is it its me my of on or our should so than that the their them then there
    these they this to was we were what when where which who whom why will with would you your
    и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только
    ее мне было вот от меня еще нет о из ему теперь когда даже ну ли если уже или ни быть был
    него до вас уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы
    тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того
    потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда
    зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти
    нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда
    лучше чуть том нельзя такой им более всегда конечно всю между
    """.split()
)


def query_terms(query: str) -> list[str]:
    terms = extract_terms(query)
    kept = [t for t in terms if t not in _STOPWORDS]
    if kept:
        terms = kept
    return terms[: config.MAX_TERMS]


def _snippet(content: str, terms: list[str], max_lines: int, max_chars: int) -> str:
    lines = content.splitlines()
    if not lines:
        return ""
    low_terms = terms
    best_idx = 0
    best_hits = 0
    for i, line in enumerate(lines):
        low = line.lower()
        hits = sum(1 for t in low_terms if t in low)
        if hits > best_hits:
            best_hits = hits
            best_idx = i
    start = max(0, best_idx - 3)
    end = min(len(lines), start + max_lines)
    text = "\n".join(lines[start:end]).rstrip()
    if end < len(lines) or len(text) > max_chars:
        if len(text) > max_chars:
            cut = text.rfind("\n", 0, max_chars)
            text = text[: cut if cut > max_chars // 2 else max_chars].rstrip()
        text += "\n... (truncated)"
    return text


def _index_state_line(store: Store, indexer: Indexer) -> str:
    st = indexer.snapshot()
    stats = store.stats()
    base = f"{stats['files']} files, {stats['chunks']} chunks"
    if st["busy"] or st["pending"]:
        total = st["total"]
        pct = f" {int(100 * st['done'] / total)}%" if total else ""
        state = f"index: building{pct} ({st['done']}/{total})" if total else "index: scanning"
        return f"{state} · {base} · partial results"
    if not st["initial_ready"]:
        return f"index: starting · {base}"
    return f"index: ready · {base}"


def rrf_fuse(
    bm25_results: list[dict[str, Any]],
    vector_hits: list[dict[str, Any]],
    k: int,
    rrf_k: int = config.RRF_K,
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion of BM25 and vector candidates (1-based ranks)."""
    fused: dict[int, dict[str, Any]] = {}

    def entry(cid: int) -> dict[str, Any]:
        e = fused.get(cid)
        if e is None:
            e = {
                "id": cid,
                "score": 0.0,
                "bm25_rank": None,
                "bm25_score": None,
                "bm25_result": None,
                "vector_rank": None,
                "vector_score": None,
            }
            fused[cid] = e
        return e

    for rank, r in enumerate(bm25_results, 1):
        cid = int(r["id"])
        e = entry(cid)
        if e["bm25_rank"] is None:
            e["bm25_rank"] = rank
            e["bm25_score"] = float(r.get("score", 0.0))
            e["bm25_result"] = r
            e["score"] += 1.0 / (rrf_k + rank)
    for rank, h in enumerate(vector_hits, 1):
        cid = int(h["id"])
        e = entry(cid)
        if e["vector_rank"] is None:
            e["vector_rank"] = rank
            e["vector_score"] = float(h.get("score", 0.0))
            e["score"] += 1.0 / (rrf_k + rank)

    big = 10**9

    def sort_key(e: dict[str, Any]) -> tuple[float, int, int, int]:
        vr = e["vector_rank"] if e["vector_rank"] is not None else big
        br = e["bm25_rank"] if e["bm25_rank"] is not None else big
        return (-e["score"], vr, br, e["id"])

    ordered = sorted(fused.values(), key=sort_key)
    return ordered[: max(0, int(k))]


def _short(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _vector_suffix(embedder: Any, vec: dict[str, Any] | None, hybrid: bool) -> str:
    embedded = total = None
    try:
        embedded, total = embedder.coverage()
    except Exception:  # noqa: BLE001
        pass
    parts: list[str] = []
    if hybrid and vec is not None:
        model = str(vec.get("model") or "")
        if embedded is not None and total is not None:
            parts.append(f"vectors {embedded}/{total}" + (f" {model}" if model else ""))
        elif model:
            parts.append(f"model {model}")
        timings = vec.get("timings") or {}
        if timings:
            detail = []
            if "ensure_ms" in timings:
                detail.append(f"start {timings['ensure_ms']:.0f}ms")
            if "tokenize_ms" in timings:
                detail.append(f"tok {timings['tokenize_ms']:.1f}ms")
            if "engine_total_ms" in timings:
                detail.append(f"engine {timings['engine_total_ms']:.1f}ms")
            if "engine_embed_ms" in timings:
                detail.append(f"embed {timings['engine_embed_ms']:.1f}ms")
            if "engine_search_ms" in timings:
                detail.append(f"cosine {timings['engine_search_ms']:.2f}ms")
            if detail:
                parts.append("[" + ", ".join(detail) + "]")
        return " · ".join(parts)
    if embedded is not None and total is not None:
        if vec is not None and vec.get("error") == "no vectors yet":
            state = "backfilling" if total else "empty"
            parts.append(f"vectors {embedded}/{total} ({state})")
        elif vec is not None and vec.get("error"):
            msg = str(vec.get("error"))
            if len(msg) > 90:
                msg = msg[:89] + "…"
            parts.append(f"vector: {msg} · vectors {embedded}/{total}")
        else:
            parts.append(f"vectors {embedded}/{total}")
    elif vec is not None and vec.get("error"):
        parts.append(f"vector: {_short(str(vec.get('error')), 90)}")
    return " · ".join(parts)


def _format_lexical(
    out: list[str],
    results: list[dict[str, Any]],
    terms: list[str],
) -> None:
    for i, r in enumerate(results, 1):
        sym = f" · {r['symbol']}" if r["symbol"] else ""
        out.append("")
        out.append(f"{i}. {r['path']}:{r['start_line']}-{r['end_line']}  score={r['score']:.2f}{sym}")
        snip = _snippet(r["content"], terms, config.SNIPPET_MAX_LINES, config.SNIPPET_MAX_CHARS)
        out.extend("   " + line for line in snip.splitlines())


def _format_hybrid(
    out: list[str],
    results: list[dict[str, Any]],
    terms: list[str],
) -> None:
    for i, r in enumerate(results, 1):
        sym = f" · {r['symbol']}" if r["symbol"] else ""
        tags: list[str] = []
        if r.get("rerank_rank") is not None:
            tags.append(f"rr #{r['rerank_rank']}")
            if r.get("rrf_rank") is not None:
                tags.append(f"rrf #{r['rrf_rank']}")
        if r.get("bm25_rank"):
            tags.append(f"bm25 #{r['bm25_rank']}")
        if r.get("vector_rank"):
            tags.append(f"vec {float(r.get('vector_score') or 0.0):.3f} #{r['vector_rank']}")
        tag = f" ({' + '.join(tags)})" if tags else ""
        out.append("")
        out.append(
            f"{i}. {r['path']}:{r['start_line']}-{r['end_line']}  score={r['score']:.4f}{tag}{sym}"
        )
        snip = _snippet(r["content"], terms, config.SNIPPET_MAX_LINES, config.SNIPPET_MAX_CHARS)
        out.extend("   " + line for line in snip.splitlines())


def _merge_timings(total: dict[str, Any], part: Any) -> None:
    if not isinstance(part, dict):
        return
    for key, val in part.items():
        try:
            num = float(val)
        except (TypeError, ValueError):
            continue
        total[key] = float(total.get(key, 0.0)) + num


def _early_exit_confident(scores: list[float]) -> bool:
    """Stop reranking once the current top-1 is clearly ahead of the runner-up."""
    if len(scores) < 2:
        return False
    ordered = sorted(scores, reverse=True)
    top = ordered[0]
    return (
        top >= config.rerank_early_min_score()
        and top - ordered[1] >= config.rerank_early_margin()
    )


_RERANK_NARROW_VECTOR_MARGIN = 0.12
_RERANK_NARROW_MIN_POOL = 6


def _rerank_pool_size(
    k: int,
    bm25_results: list[dict[str, Any]],
    vector_hits: list[dict[str, Any]],
) -> int:
    pool = max(k, config.rerank_top()) if config.rerank_enabled() else k
    if not config.rerank_enabled() or not bm25_results or len(vector_hits) < 2:
        return pool
    try:
        bm25_top = int(bm25_results[0]["id"])
        vec_top = int(vector_hits[0]["id"])
        vec_score = float(vector_hits[0].get("score", 0.0))
        vec_second = float(vector_hits[1].get("score", 0.0))
    except (KeyError, TypeError, ValueError):
        return pool
    if (
        bm25_top == vec_top
        and vec_score - vec_second >= _RERANK_NARROW_VECTOR_MARGIN
    ):
        return min(pool, max(k, _RERANK_NARROW_MIN_POOL))
    return pool


def _rerank_candidates(
    embedder: Any,
    query: str,
    candidates: list[dict[str, Any]],
    k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Applies the cross-encoder rerank stage after RRF; falls back to RRF order."""
    info: dict[str, Any] = {
        "enabled": config.rerank_enabled(),
        "applied": False,
        "error": None,
    }
    for i, r in enumerate(candidates, 1):
        r["rrf_rank"] = i
        r["rrf_score"] = r.get("score", 0.0)
    if not info["enabled"] or len(candidates) <= 1:
        return candidates[:k], info
    fn = getattr(embedder, "rerank", None)
    if not callable(fn):
        info["error"] = "reranker unavailable"
        return candidates[:k], info

    model_name = config.reranker_model_name()
    all_docs = [chunk_rerank_text(r) for r in candidates]
    scores_by_idx: dict[int, float] = {}
    timings: dict[str, Any] = {}
    prefetch_used = False
    lookup = getattr(embedder, "rerank_cache_lookup", None)
    if callable(lookup):
        try:
            cache_view = lookup(query, all_docs)
        except Exception:  # noqa: BLE001 - cache lookup must never break search
            cache_view = None
        if isinstance(cache_view, dict):
            prefetch_used = True
            hits = cache_view.get("hits")
            if isinstance(hits, dict):
                for key, val in hits.items():
                    try:
                        idx = int(key)
                        score = float(val[0])
                    except (IndexError, KeyError, TypeError, ValueError):
                        continue
                    if 0 <= idx < len(candidates) and math.isfinite(score):
                        scores_by_idx[idx] = score
            raw_lookup_timings = cache_view.get("timings")
            if isinstance(raw_lookup_timings, dict):
                _merge_timings(timings, raw_lookup_timings)

    early_enabled = config.rerank_early_exit()
    early_stopped = False
    if (
        early_enabled
        and len(scores_by_idx) < len(candidates)
        and len(scores_by_idx) >= k
        and _early_exit_confident(list(scores_by_idx.values()))
    ):
        early_stopped = True
    miss_indices = (
        []
        if early_stopped
        else [i for i in range(len(candidates)) if i not in scores_by_idx]
    )
    batch_size = config.rerank_batch_size()
    if batch_size <= 0 or batch_size >= len(miss_indices):
        batch_size = max(1, len(miss_indices))
    for batch_start in range(0, len(miss_indices), batch_size):
        batch_idx = miss_indices[batch_start : batch_start + batch_size]
        docs = [all_docs[i] for i in batch_idx]
        try:
            rr = fn(query, docs)
        except Exception as exc:  # noqa: BLE001
            info["error"] = f"{type(exc).__name__}: {exc}"
            return candidates[:k], info
        if not isinstance(rr, dict) or not rr.get("ok"):
            err = rr.get("error") if isinstance(rr, dict) else None
            info["error"] = str(err or "reranker unavailable")
            return candidates[:k], info
        try:
            part = [float(x) for x in (rr.get("scores") or [])]
        except (TypeError, ValueError):
            part = []
        if len(part) != len(batch_idx) or not all(math.isfinite(s) for s in part):
            info["error"] = "malformed rerank scores"
            return candidates[:k], info
        for pos, idx in enumerate(batch_idx):
            scores_by_idx[idx] = part[pos]
        rr_timings = rr.get("timings")
        if prefetch_used and isinstance(rr_timings, dict):
            rr_timings = {
                k: v
                for k, v in rr_timings.items()
                if k not in ("cache_ms", "cache_hits", "cache_misses")
            }
        _merge_timings(timings, rr_timings)
        model_name = str(rr.get("model") or model_name)
        next_start = batch_start + len(batch_idx)
        if (
            early_enabled
            and next_start < len(miss_indices)
            and len(scores_by_idx) >= k
            and _early_exit_confident(list(scores_by_idx.values()))
        ):
            early_stopped = True
            break

    order = sorted(scores_by_idx, key=lambda i: (-scores_by_idx[i], i))
    for rank, i in enumerate(order, 1):
        candidates[i]["rerank_score"] = scores_by_idx[i]
        candidates[i]["rerank_rank"] = rank
        candidates[i]["score"] = scores_by_idx[i]
    chosen = [candidates[i] for i in order[:k]]
    info.update(
        {
            "applied": True,
            "model": model_name,
            "count": len(scores_by_idx),
            "pool": len(candidates),
            "top": len(chosen),
            "early_exit": early_stopped,
            "timings": timings,
        }
    )
    return chosen, info


def _rerank_suffix(info: dict[str, Any] | None) -> str:
    if not info or not info.get("enabled"):
        return ""
    if info.get("applied"):
        detail: list[str] = []
        timings = info.get("timings") or {}
        try:
            if "tokenize_ms" in timings:
                detail.append(f"tok {float(timings['tokenize_ms']):.1f}ms")
            if "engine_total_ms" in timings:
                detail.append(f"engine {float(timings['engine_total_ms']):.0f}ms")
            if "engine_npu_ms" in timings:
                detail.append(f"npu {float(timings['engine_npu_ms']):.0f}ms")
            if "engine_host_ms" in timings:
                detail.append(f"host {float(timings['engine_host_ms']):.0f}ms")
            hits = int(timings.get("cache_hits") or 0)
            misses = int(timings.get("cache_misses") or 0)
            if hits > 0:
                detail.append(f"cache {hits}/{hits + misses}")
        except (TypeError, ValueError):
            detail = []
        count = info.get("count")
        pool = info.get("pool")
        if info.get("early_exit") and pool and count is not None and int(pool) > int(count):
            label = f"{count}/{pool}→{info.get('top')} (early)"
        else:
            label = f"{count}→{info.get('top')}"
        suffix = f"rerank {info.get('model') or config.reranker_model_name()} {label}"
        if detail:
            suffix += " [" + ", ".join(detail) + "]"
        return suffix
    err = info.get("error")
    if err:
        return f"rerank unavailable: {_short(str(err), 90)}"
    return ""


def do_search(
    store: Store,
    indexer: Indexer,
    query: str,
    k: int = config.DEFAULT_K,
    path: str | None = None,
    embedder: Any = None,
) -> str:
    query = (query or "").strip()
    if not query:
        return "rag_search: empty query."
    k = max(1, min(config.MAX_K, int(k)))
    terms = query_terms(query)
    if not terms:
        return f'rag_search: no searchable terms in "{query}".'

    # Wait briefly for the initial scan so the first call is usually meaningful.
    if not indexer.initial_ready.is_set():
        indexer.initial_ready.wait(config.INITIAL_WAIT_SECONDS)

    if embedder is not None:
        act = getattr(embedder, "activate", None)
        if callable(act):
            try:
                act()
            except Exception:  # noqa: BLE001
                pass

    # A quick git check refreshes 1-3 changed files synchronously; larger change
    # sets wake the background worker and leave the index as-is for this search.
    refresh = getattr(indexer, "refresh_for_search", None)
    if callable(refresh):
        try:
            refresh()
        except Exception:  # noqa: BLE001 - stale refresh must never break search
            pass

    cand_k = min(config.HYBRID_CAND_MAX, max(k * 4, config.HYBRID_CAND_MIN)) if embedder else k
    path_filter = (path or "").strip() or None
    results = store.search_bm25(terms, k=cand_k, path_filter=path_filter, match="and")
    match_used = "AND"
    if len(results) < cand_k and len(terms) > 1:
        extra = store.search_bm25(terms, k=cand_k, path_filter=path_filter, match="or")
        seen = {r["id"] for r in results}
        added = False
        for r in extra:
            if r["id"] not in seen and len(results) < cand_k:
                results.append(r)
                seen.add(r["id"])
                added = True
        if added:
            match_used = "AND+OR"

    st = indexer.snapshot()
    if embedder is not None:
        vec: dict[str, Any]
        try:
            vec = embedder.search_vectors(query, k=cand_k, path_filter=path_filter)
        except Exception as exc:  # noqa: BLE001
            vec = {"ok": False, "hits": [], "error": f"{type(exc).__name__}: {exc}", "model": "", "count": 0}
        if vec.get("ok"):
            pool_n = _rerank_pool_size(k, results, vec.get("hits") or [])
            fused = rrf_fuse(results, vec.get("hits") or [], pool_n, config.RRF_K)
            missing_ids = [e["id"] for e in fused if e["bm25_result"] is None]
            rows = store.get_chunks_by_ids(missing_ids) if missing_ids else {}
            rrf_results: list[dict[str, Any]] = []
            for e in fused:
                base = e["bm25_result"]
                if base is None:
                    base = rows.get(e["id"])
                    if base is None:
                        continue
                r = dict(base)
                r["score"] = e["score"]
                r["bm25_rank"] = e["bm25_rank"]
                r["bm25_score"] = e["bm25_score"]
                r["vector_rank"] = e["vector_rank"]
                r["vector_score"] = e["vector_score"]
                rrf_results.append(r)
            final_results, rerank_info = _rerank_candidates(embedder, query, rrf_results, k)
            vec_suffix = _vector_suffix(embedder, vec, True)
            rerank_suffix = _rerank_suffix(rerank_info)
            header = (
                f'rag_search "{query}" · {len(final_results)} result(s) · hybrid BM25+vector RRF ({match_used})'
                + (f" · {rerank_suffix}" if rerank_suffix else "")
                + (f" · {vec_suffix}" if vec_suffix else "")
                + (f' · path~"{path_filter}"' if path_filter else "")
                + f" · {_index_state_line(store, indexer)}"
            )
            if not final_results:
                lines = [header]
                if st["busy"] or st["pending"]:
                    lines.append("Index is still being built — try again in a moment, or use rag_status.")
                else:
                    lines.append(
                        "No matches in BM25 or vector candidates. Try rephrasing, fewer terms, "
                        "or check rag_status (index/embeddings coverage)."
                    )
                return "\n".join(lines)
            out = [header]
            _format_hybrid(out, final_results, terms)
            return "\n".join(out)
        # Vector stage unavailable -> lexical fallback.
        results = results[:k]
        vec_suffix = _vector_suffix(embedder, vec, False)
        header = (
            f'rag_search "{query}" · {len(results)} result(s) · BM25 lexical ({match_used})'
            + (f" · {vec_suffix}" if vec_suffix else "")
            + (f' · path~"{path_filter}"' if path_filter else "")
            + f" · {_index_state_line(store, indexer)}"
        )
        if not results:
            lines = [header]
            if st["busy"] or st["pending"]:
                lines.append("Index is still being built — try again in a moment, or use rag_status.")
            else:
                lines.append(
                    "No lexical matches for terms: " + ", ".join(terms) + ". "
                    "Try fewer/more specific identifiers, or check rag_status (is the right workspace indexed?)."
                )
            return "\n".join(lines)
        out = [header]
        _format_lexical(out, results, terms)
        return "\n".join(out)

    # Lexical-only mode (embedder disabled / absent).
    header = (
        f'rag_search "{query}" · {len(results)} result(s) · BM25 lexical ({match_used})'
        + (f' · path~"{path_filter}"' if path_filter else "")
        + f" · {_index_state_line(store, indexer)}"
    )
    if not results:
        lines = [header]
        if st["busy"] or st["pending"]:
            lines.append("Index is still being built — try again in a moment, or use rag_status.")
        else:
            lines.append(
                "No lexical matches for terms: " + ", ".join(terms) + ". "
                "Try fewer/more specific identifiers, or check rag_status (is the right workspace indexed?)."
            )
        return "\n".join(lines)
    out = [header]
    _format_lexical(out, results, terms)
    return "\n".join(out)
