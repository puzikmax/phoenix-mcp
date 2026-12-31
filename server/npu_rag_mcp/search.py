"""Query handling and result formatting: BM25 + vector RRF + rerank."""

from __future__ import annotations

import fnmatch
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config, vectors
from .chunker import extract_terms
from .embeddings import chunk_rerank_text
from .indexer import Indexer
from .store import Store


@dataclass
class WorkspaceSource:
    """An already-indexed workspace searched alongside the primary one."""

    root: Path | None
    store: Store
    embedder: Any = None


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


def rrf_fuse_multi(
    groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    k: int,
    rrf_k: int = config.RRF_K,
) -> list[dict[str, Any]]:
    """Common RRF across workspaces; chunk ids are namespaced by source index."""
    fused: dict[tuple[int, int], dict[str, Any]] = {}

    def entry(source: int, cid: int) -> dict[str, Any]:
        key = (source, cid)
        e = fused.get(key)
        if e is None:
            e = {
                "id": cid,
                "source": source,
                "score": 0.0,
                "bm25_rank": None,
                "bm25_score": None,
                "bm25_result": None,
                "vector_rank": None,
                "vector_score": None,
            }
            fused[key] = e
        return e

    for source, (bm25_results, vector_hits) in enumerate(groups):
        for rank, r in enumerate(bm25_results, 1):
            cid = int(r["id"])
            e = entry(source, cid)
            if e["bm25_rank"] is None:
                e["bm25_rank"] = rank
                e["bm25_score"] = float(r.get("score", 0.0))
                e["bm25_result"] = r
                e["score"] += 1.0 / (rrf_k + rank)
        for rank, h in enumerate(vector_hits, 1):
            cid = int(h["id"])
            e = entry(source, cid)
            if e["vector_rank"] is None:
                e["vector_rank"] = rank
                e["vector_score"] = float(h.get("score", 0.0))
                e["score"] += 1.0 / (rrf_k + rank)

    big = 10**9

    def sort_key(e: dict[str, Any]) -> tuple[float, int, int, int, int]:
        vr = e["vector_rank"] if e["vector_rank"] is not None else big
        br = e["bm25_rank"] if e["bm25_rank"] is not None else big
        return (-e["score"], vr, br, int(e["source"]), int(e["id"]))

    ordered = sorted(fused.values(), key=sort_key)
    return ordered[: max(0, int(k))]


def _workspace_labels(roots: list[Path | None]) -> list[str]:
    bases: list[str] = []
    for i, root in enumerate(roots):
        if root is not None and root.name:
            bases.append(root.name)
        elif root is not None:
            bases.append(str(root))
        else:
            bases.append(f"workspace-{i + 1}")
    counts: dict[str, int] = {}
    for base in bases:
        counts[base.lower()] = counts.get(base.lower(), 0) + 1
    labels: list[str] = []
    for root, base in zip(roots, bases):
        if counts[base.lower()] > 1:
            suffix = (
                config.workspace_key(root)[:6]
                if root is not None
                else str(len(labels))
            )
            labels.append(f"{base}@{suffix}")
        else:
            labels.append(base)
    return labels


def _bm25_candidates(
    store: Store,
    terms: list[str],
    k: int,
    path_filter: str | None,
) -> tuple[list[dict[str, Any]], str]:
    results = store.search_bm25(terms, k=k, path_filter=path_filter, match="and")
    match_used = "AND"
    if len(results) < k and len(terms) > 1:
        extra = store.search_bm25(terms, k=k, path_filter=path_filter, match="or")
        seen = {r["id"] for r in results}
        added = False
        for r in extra:
            if r["id"] not in seen and len(results) < k:
                results.append(r)
                seen.add(r["id"])
                added = True
        if added:
            match_used = "AND+OR"
    return results, match_used


def _merge_lexical_lists(
    lists: list[list[dict[str, Any]]], k: int
) -> list[dict[str, Any]]:
    """Round-robin merge of per-workspace BM25 lists to keep top ranks fair."""
    if len(lists) == 1:
        return lists[0][:k]
    merged: list[dict[str, Any]] = []
    rank = 0
    while len(merged) < k:
        progressed = False
        for lst in lists:
            if rank < len(lst):
                merged.append(lst[rank])
                progressed = True
                if len(merged) >= k:
                    break
        if not progressed:
            break
        rank += 1
    return merged


def _apply_glob(
    results: list[dict[str, Any]],
    glob_pattern: str | None,
    notes: list[str],
) -> list[dict[str, Any]]:
    """Post-filter final results by an fnmatch pattern on the chunk path."""
    if not glob_pattern:
        return results
    kept = [r for r in results if fnmatch.fnmatch(str(r.get("path") or ""), glob_pattern)]
    dropped = len(results) - len(kept)
    if dropped:
        notes.append(f'glob "{glob_pattern}" filtered {dropped} result(s)')
    return kept


def _apply_min_score(
    results: list[dict[str, Any]],
    min_score: float | None,
    rerank_info: dict[str, Any] | None,
    notes: list[str],
) -> list[dict[str, Any]]:
    """Cut final results below the reranker sigmoid score; ignore without rerank."""
    if min_score is None:
        return results
    if not rerank_info or not rerank_info.get("applied"):
        notes.append("min_score ignored: rerank not applied (disabled or unavailable)")
        return results
    kept = [
        r for r in results if float(r.get("rerank_score") or 0.0) >= float(min_score)
    ]
    dropped = len(results) - len(kept)
    if dropped:
        notes.append(f"min_score={float(min_score):.2f} filtered {dropped} result(s)")
    return kept


def _apply_diversity(
    results: list[dict[str, Any]],
    max_per_file: int,
) -> list[dict[str, Any]]:
    """Greedy diversity pass: at most `max_per_file` chunks per file up front.

    Excess chunks are deferred to the tail (not dropped), so they still appear
    when k is not filled by the diversified head.
    """
    if max_per_file <= 0 or len(results) <= 1:
        return results
    counts: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    for r in results:
        path = str(r.get("path") or "")
        used = counts.get(path, 0)
        if used < max_per_file:
            counts[path] = used + 1
            kept.append(r)
        else:
            deferred.append(r)
    return kept + deferred


def _postprocess_results(
    results: list[dict[str, Any]],
    *,
    glob_pattern: str | None,
    min_score: float | None,
    rerank_info: dict[str, Any] | None,
    notes: list[str],
) -> list[dict[str, Any]]:
    results = _apply_glob(results, glob_pattern, notes)
    results = _apply_min_score(results, min_score, rerank_info, notes)
    return _apply_diversity(results, config.DIVERSITY_MAX_PER_FILE)


def _start_output(header: str, notes: list[str] | None) -> list[str]:
    out = [header]
    for note in notes or ():
        out.append(f"note: {note}")
    return out


def _short(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _vector_suffix_parts(
    embedded: int | None,
    total: int | None,
    vec: dict[str, Any] | None,
    hybrid: bool,
) -> str:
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


def _vector_suffix(embedder: Any, vec: dict[str, Any] | None, hybrid: bool) -> str:
    embedded = total = None
    try:
        embedded, total = embedder.coverage()
    except Exception:  # noqa: BLE001
        pass
    return _vector_suffix_parts(embedded, total, vec, hybrid)


def _multi_vector_suffix(
    embedders: list[Any],
    vecs: list[dict[str, Any]],
    hybrid: bool,
) -> str:
    embedded_total = 0
    total_total = 0
    have_cov = False
    for emb in embedders:
        if emb is None:
            continue
        try:
            embedded, total = emb.coverage()
        except Exception:  # noqa: BLE001
            continue
        if embedded is not None and total is not None:
            have_cov = True
            embedded_total += int(embedded)
            total_total += int(total)
    embedded = embedded_total if have_cov else None
    total = total_total if have_cov else None
    if hybrid:
        model = ""
        timings: dict[str, float] = {}
        for vec in vecs:
            if not isinstance(vec, dict) or not vec.get("ok"):
                continue
            if not model:
                model = str(vec.get("model") or "")
            _merge_timings(timings, vec.get("timings") or {})
        return _vector_suffix_parts(embedded, total, {"model": model, "timings": timings}, True)
    if not any(emb is not None for emb in embedders):
        return ""
    err = None
    for vec in vecs:
        if not isinstance(vec, dict) or not vec.get("error"):
            continue
        candidate = str(vec["error"])
        if candidate != "embeddings disabled":
            err = candidate
            break
        err = candidate
    synthetic = {"error": err} if err else None
    return _vector_suffix_parts(embedded, total, synthetic, False)


def _format_lexical(
    out: list[str],
    results: list[dict[str, Any]],
    terms: list[str],
    max_chars: int | None = None,
) -> None:
    limit = config.SNIPPET_MAX_CHARS if max_chars is None else max_chars
    for i, r in enumerate(results, 1):
        ws = f"[{r['workspace']}] " if r.get("workspace") else ""
        sym = f" · {r['symbol']}" if r["symbol"] else ""
        out.append("")
        out.append(f"{i}. {ws}{r['path']}:{r['start_line']}-{r['end_line']}  score={r['score']:.2f}{sym}")
        snip = _snippet(r["content"], terms, config.SNIPPET_MAX_LINES, limit)
        out.extend("   " + line for line in snip.splitlines())


def _format_hybrid(
    out: list[str],
    results: list[dict[str, Any]],
    terms: list[str],
    max_chars: int | None = None,
) -> None:
    for i, r in enumerate(results, 1):
        ws = f"[{r['workspace']}] " if r.get("workspace") else ""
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
            f"{i}. {ws}{r['path']}:{r['start_line']}-{r['end_line']}  score={r['score']:.4f}{tag}{sym}"
        )
        limit = config.SNIPPET_MAX_CHARS if max_chars is None else max_chars
        snip = _snippet(r["content"], terms, config.SNIPPET_MAX_LINES, limit)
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
    all_docs: list[str] = []
    for r in candidates:
        doc = chunk_rerank_text(r)
        workspace = r.get("workspace")
        if workspace:
            doc = f"{workspace}\n{doc}"
        all_docs.append(doc)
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


def _vector_identity(embedder: Any) -> dict[str, Any]:
    fn = getattr(embedder, "vector_identity", None)
    if not callable(fn):
        return {}
    try:
        info = fn()
    except Exception:  # noqa: BLE001 - preflight must never break search
        return {}
    return info if isinstance(info, dict) else {}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _do_search_multi(
    *,
    query: str,
    k: int,
    path_filter: str | None,
    terms: list[str],
    store: Store,
    indexer: Indexer,
    embedder: Any,
    extra_sources: list[WorkspaceSource],
    notes: list[str] | None,
    mode: str = "hybrid",
    min_score: float | None = None,
    glob: str | None = None,
    max_chars: int | None = None,
) -> str:
    all_sources = [
        WorkspaceSource(
            root=getattr(indexer, "root", None),
            store=store,
            embedder=embedder,
        )
    ]
    all_sources.extend(extra_sources)
    all_labels = _workspace_labels([s.root for s in all_sources])
    matched_index: int | None = None
    effective_path = path_filter
    if path_filter:
        norm_filter = path_filter.replace("\\", "/")
        low_filter = norm_filter.lower()
        for i, label in enumerate(all_labels):
            low_label = label.lower()
            if low_filter == low_label or low_filter.startswith(low_label + "/"):
                matched_index = i
                rest = norm_filter[len(label):]
                effective_path = rest[1:] if rest.startswith("/") else rest
                if not effective_path:
                    effective_path = None
                break
    if matched_index is not None:
        sources = [all_sources[matched_index]]
        labels = [all_labels[matched_index]]
        source_paths: list[str | None] = [effective_path]
    else:
        sources = all_sources
        labels = all_labels
        source_paths = [path_filter] * len(sources)
    labels_str = ", ".join(labels)
    all_notes = list(notes or [])
    use_bm25 = mode != "semantic"
    use_vector = mode != "lexical" and any(s.embedder is not None for s in sources)
    cand_k = (
        min(config.HYBRID_CAND_MAX, max(k * 4, config.HYBRID_CAND_MIN))
        if use_vector
        else k
    )

    bm25_lists: list[list[dict[str, Any]]] = []
    match_flags: list[str] = []
    if use_bm25:
        for i, source in enumerate(sources):
            bm, mu = _bm25_candidates(source.store, terms, cand_k, source_paths[i])
            bm25_lists.append(bm)
            match_flags.append(mu)
    else:
        bm25_lists = [[] for _ in sources]
        match_flags = ["AND"] * len(sources)
    match_used = "AND+OR" if "AND+OR" in match_flags else "AND"

    vecs: list[dict[str, Any]] = []
    any_vec_ok = False
    primary_identity = _vector_identity(sources[0].embedder) if use_vector else None
    for i, source in enumerate(sources):
        if not use_vector:
            break
        emb = source.embedder
        if emb is None:
            vecs.append(
                {
                    "ok": False,
                    "hits": [],
                    "error": "embeddings disabled",
                    "model": "",
                    "count": 0,
                }
            )
            continue
        # Preflight extra workspaces against the primary model/version so an
        # obviously incompatible sidecar never costs tokenization + HTTP 400.
        if i > 0 and primary_identity:
            info = _vector_identity(emb)
            if info:
                pmodel = str(primary_identity.get("model") or "")
                p_dim = _safe_int(primary_identity.get("dim"))
                pmver = _safe_int(primary_identity.get("version"))
                emodel = str(info.get("model") or "")
                e_dim = _safe_int(info.get("dim"))
                ever = _safe_int(info.get("version"))
                err = ""
                if pmodel and p_dim > 0 and (emodel != pmodel or e_dim != p_dim):
                    err = (
                        f"model mismatch: workspace={emodel or '?'} ({e_dim}d), "
                        f"primary={pmodel} ({p_dim}d)"
                    )
                elif ever != vectors.VERSION or (pmver and pmver != ever):
                    err = (
                        f"sidecar version mismatch: workspace={ever}, "
                        f"primary={pmver or vectors.VERSION}"
                    )
                if err:
                    vecs.append(
                        {
                            "ok": False,
                            "hits": [],
                            "error": err,
                            "model": emodel,
                            "dim": e_dim,
                            "count": 0,
                        }
                    )
                    all_notes.append(
                        f"{labels[i]}: vector unavailable ({_short(err, 80)})"
                    )
                    continue
                if _safe_int(info.get("count")) <= 0:
                    vecs.append(
                        {
                            "ok": False,
                            "hits": [],
                            "error": "no vectors yet",
                            "model": emodel,
                            "dim": e_dim,
                            "count": 0,
                        }
                    )
                    continue
        try:
            vec = emb.search_vectors(query, k=cand_k, path_filter=source_paths[i])
        except Exception as exc:  # noqa: BLE001
            vec = {
                "ok": False,
                "hits": [],
                "error": f"{type(exc).__name__}: {exc}",
                "model": "",
                "count": 0,
            }
        if not isinstance(vec, dict):
            vec = {
                "ok": False,
                "hits": [],
                "error": "malformed vector response",
                "model": "",
                "count": 0,
            }
        if vec.get("ok"):
            any_vec_ok = True
        else:
            err = str(vec.get("error") or "")
            if err and err not in ("embeddings disabled", "no vectors yet"):
                all_notes.append(f"{labels[i]}: vector unavailable ({_short(err, 80)})")
        vecs.append(vec)

    st = indexer.snapshot()
    ws_header = f" · workspaces={len(sources)} ({labels_str})"

    if any_vec_ok:
        groups: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
        for i in range(len(sources)):
            hits = (vecs[i].get("hits") or []) if vecs[i].get("ok") else []
            groups.append((bm25_lists[i], hits))
        pool_n = max(k, config.rerank_top()) if config.rerank_enabled() else k
        fused = rrf_fuse_multi(groups, pool_n, config.RRF_K)
        missing_by_source: dict[int, list[int]] = {}
        for e in fused:
            if e["bm25_result"] is None:
                missing_by_source.setdefault(int(e["source"]), []).append(int(e["id"]))
        rows_by_source = {
            src_idx: sources[src_idx].store.get_chunks_by_ids(ids)
            for src_idx, ids in missing_by_source.items()
        }
        rrf_results: list[dict[str, Any]] = []
        for e in fused:
            src_idx = int(e["source"])
            base = e["bm25_result"]
            if base is None:
                base = rows_by_source.get(src_idx, {}).get(int(e["id"]))
                if base is None:
                    continue
            r = dict(base)
            r["score"] = e["score"]
            r["bm25_rank"] = e["bm25_rank"]
            r["bm25_score"] = e["bm25_score"]
            r["vector_rank"] = e["vector_rank"]
            r["vector_score"] = e["vector_score"]
            r["workspace"] = labels[src_idx]
            rrf_results.append(r)
        rerank_embedder = embedder
        if rerank_embedder is None:
            rerank_embedder = next(
                (s.embedder for s in sources if s.embedder is not None), None
            )
        final_results, rerank_info = _rerank_candidates(
            rerank_embedder, query, rrf_results, k
        )
        final_results = _postprocess_results(
            final_results,
            glob_pattern=glob,
            min_score=min_score,
            rerank_info=rerank_info,
            notes=all_notes,
        )
        vec_suffix = _multi_vector_suffix(
            [s.embedder for s in sources], vecs, True
        )
        rerank_suffix = _rerank_suffix(rerank_info)
        mode_label = (
            "semantic vector RRF"
            if mode == "semantic"
            else f"hybrid BM25+vector RRF ({match_used})"
        )
        header = (
            f'rag_search "{query}" · {len(final_results)} result(s) · {mode_label}'
            + ws_header
            + (f" · {rerank_suffix}" if rerank_suffix else "")
            + (f" · {vec_suffix}" if vec_suffix else "")
            + (f' · path~"{path_filter}"' if path_filter else "")
            + f" · {_index_state_line(store, indexer)}"
        )
        if not final_results:
            lines = _start_output(header, all_notes)
            if st["busy"] or st["pending"]:
                lines.append(
                    "Index is still being built — try again in a moment, or use rag_status."
                )
            else:
                lines.append(
                    "No matches in BM25 or vector candidates across the searched workspaces. "
                    "Try rephrasing, fewer terms, or check rag_status (index/embeddings coverage)."
                )
            return "\n".join(lines)
        out = _start_output(header, all_notes)
        _format_hybrid(out, final_results, terms, max_chars)
        return "\n".join(out)

    if mode == "semantic":
        all_notes.append(
            "semantic mode: vector search unavailable, fell back to BM25"
        )
        if not use_bm25:
            for i, source in enumerate(sources):
                bm, mu = _bm25_candidates(source.store, terms, k, source_paths[i])
                bm25_lists[i] = bm
                match_flags[i] = mu
            match_used = "AND+OR" if "AND+OR" in match_flags else "AND"
    tagged_lists: list[list[dict[str, Any]]] = []
    for i, bm in enumerate(bm25_lists):
        tagged_lists.append(
            [dict(r, workspace=labels[i]) for r in bm[:k]]
        )
    results = _merge_lexical_lists(tagged_lists, k)
    results = _postprocess_results(
        results,
        glob_pattern=glob,
        min_score=min_score,
        rerank_info=None,
        notes=all_notes,
    )
    vec_suffix = _multi_vector_suffix([s.embedder for s in sources], vecs, False)
    header = (
        f'rag_search "{query}" · {len(results)} result(s) · BM25 lexical ({match_used})'
        + ws_header
        + (f" · {vec_suffix}" if vec_suffix else "")
        + (f' · path~"{path_filter}"' if path_filter else "")
        + f" · {_index_state_line(store, indexer)}"
    )
    if not results:
        lines = _start_output(header, all_notes)
        if st["busy"] or st["pending"]:
            lines.append(
                "Index is still being built — try again in a moment, or use rag_status."
            )
        else:
            lines.append(
                "No lexical matches for terms: "
                + ", ".join(terms)
                + " across the searched workspaces. "
                "Try fewer/more specific identifiers, or check rag_status (is the right workspace indexed?)."
            )
        return "\n".join(lines)
    out = _start_output(header, all_notes)
    _format_lexical(out, results, terms, max_chars)
    return "\n".join(out)


def do_search(
    store: Store,
    indexer: Indexer,
    query: str,
    k: int = config.DEFAULT_K,
    path: str | None = None,
    embedder: Any = None,
    extra_sources: list[WorkspaceSource] | None = None,
    notes: list[str] | None = None,
    mode: str = "hybrid",
    min_score: float | None = None,
    glob: str | None = None,
    max_chars: int | None = None,
) -> str:
    query = (query or "").strip()
    if not query:
        return "rag_search: empty query."
    k = max(1, min(config.MAX_K, int(k)))
    terms = query_terms(query)
    if not terms:
        return f'rag_search: no searchable terms in "{query}".'

    mode = str(mode or "hybrid").strip().lower()
    if mode not in config.SEARCH_MODES:
        mode = "hybrid"
    if min_score is not None:
        try:
            min_score = max(0.0, min(1.0, float(min_score)))
        except (TypeError, ValueError):
            min_score = None
    if max_chars is not None:
        try:
            max_chars = max(1, min(config.MAX_CHARS_LIMIT, int(max_chars)))
        except (TypeError, ValueError):
            max_chars = None
    glob = (glob or "").strip() or None
    all_notes = list(notes or [])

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

    path_filter = (path or "").strip() or None
    if extra_sources:
        return _do_search_multi(
            query=query,
            k=k,
            path_filter=path_filter,
            terms=terms,
            store=store,
            indexer=indexer,
            embedder=embedder,
            extra_sources=extra_sources,
            notes=notes,
            mode=mode,
            min_score=min_score,
            glob=glob,
            max_chars=max_chars,
        )

    use_bm25 = mode != "semantic"
    use_vector = mode != "lexical" and embedder is not None
    cand_k = (
        min(config.HYBRID_CAND_MAX, max(k * 4, config.HYBRID_CAND_MIN))
        if use_vector
        else k
    )
    if use_bm25:
        results, match_used = _bm25_candidates(store, terms, cand_k, path_filter)
    else:
        results, match_used = [], "AND"

    st = indexer.snapshot()
    vec: dict[str, Any] | None = None
    if use_vector:
        try:
            vec = embedder.search_vectors(query, k=cand_k, path_filter=path_filter)
        except Exception as exc:  # noqa: BLE001
            vec = {"ok": False, "hits": [], "error": f"{type(exc).__name__}: {exc}", "model": "", "count": 0}
        if not isinstance(vec, dict):
            vec = {"ok": False, "hits": [], "error": "malformed vector response", "model": "", "count": 0}
    if vec is not None and vec.get("ok"):
        bm25_list = results if use_bm25 else []
        pool_n = _rerank_pool_size(k, bm25_list, vec.get("hits") or [])
        fused = rrf_fuse(bm25_list, vec.get("hits") or [], pool_n, config.RRF_K)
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
        final_results = _postprocess_results(
            final_results,
            glob_pattern=glob,
            min_score=min_score,
            rerank_info=rerank_info,
            notes=all_notes,
        )
        vec_suffix = _vector_suffix(embedder, vec, True)
        rerank_suffix = _rerank_suffix(rerank_info)
        mode_label = (
            "semantic vector RRF"
            if mode == "semantic"
            else f"hybrid BM25+vector RRF ({match_used})"
        )
        header = (
            f'rag_search "{query}" · {len(final_results)} result(s) · {mode_label}'
            + (f" · {rerank_suffix}" if rerank_suffix else "")
            + (f" · {vec_suffix}" if vec_suffix else "")
            + (f' · path~"{path_filter}"' if path_filter else "")
            + f" · {_index_state_line(store, indexer)}"
        )
        if not final_results:
            lines = _start_output(header, all_notes)
            if st["busy"] or st["pending"]:
                lines.append("Index is still being built — try again in a moment, or use rag_status.")
            else:
                lines.append(
                    "No matches in BM25 or vector candidates. Try rephrasing, fewer terms, "
                    "or check rag_status (index/embeddings coverage)."
                )
            return "\n".join(lines)
        out = _start_output(header, all_notes)
        _format_hybrid(out, final_results, terms, max_chars)
        return "\n".join(out)

    # Vector stage unavailable (or lexical/semantic fallback) -> BM25 lexical.
    if mode == "semantic":
        all_notes.append(
            "semantic mode: vector search unavailable, fell back to BM25"
        )
        if not use_bm25:
            results, match_used = _bm25_candidates(store, terms, k, path_filter)
    results = results[:k]
    results = _postprocess_results(
        results,
        glob_pattern=glob,
        min_score=min_score,
        rerank_info=None,
        notes=all_notes,
    )
    vec_suffix = _vector_suffix(embedder, vec, False) if vec is not None else ""
    header = (
        f'rag_search "{query}" · {len(results)} result(s) · BM25 lexical ({match_used})'
        + (f" · {vec_suffix}" if vec_suffix else "")
        + (f' · path~"{path_filter}"' if path_filter else "")
        + f" · {_index_state_line(store, indexer)}"
    )
    if not results:
        lines = _start_output(header, all_notes)
        if st["busy"] or st["pending"]:
            lines.append("Index is still being built — try again in a moment, or use rag_status.")
        else:
            lines.append(
                "No lexical matches for terms: " + ", ".join(terms) + ". "
                "Try fewer/more specific identifiers, or check rag_status (is the right workspace indexed?)."
            )
        return "\n".join(lines)
    out = _start_output(header, all_notes)
    _format_lexical(out, results, terms, max_chars)
    return "\n".join(out)
