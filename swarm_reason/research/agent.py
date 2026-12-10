"""Bounded 2-wave ResearchAgent (Gemini/Judge per-page extract & local fallback) and dossier rendering."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

from ..backends import RunCancelled
from .. import writing
from .activity import SearchRequest
from .extract import (
    _base_host,
    _date_sort_key,
    _extract_relevant_passage,
    _is_duplicate_evidence,
    canonicalize_url,
    evaluate_extracted_result,
    host_authority_tier,
    is_duplicate_claim,
    is_paraphrase_duplicate,
    sanitize_passage,
    triage_serp_hits,
)
from .searxng import PublicWebFetcher, ReplayFetcher, SourceFetcher
from .types import (
    CLAIM_REQUEST,
    DEFAULT_MAX_CLAIMS,
    DEFAULT_MAX_RENDER_CHARS,
    DEFAULT_MAX_TOTAL_RECORDS,
    FOLLOWUP_RESEARCH_REQUEST,
    PLAN_RESEARCH_REQUEST,
    ClaimQuery,
    EvidenceRecord,
    EvidenceSnapshot,
    ResearchBudget,
    ResearchPhaseResult,
    SearchHit,
    _VERIFIED_STANCES,
    compute_research_budget,
)
from .verify import (
    ConfidentialityGuard,
    ResearchLLM,
    apply_finding,
    build_research_llm,
    build_verification_prompt,
    contains_confidential_leak,
    extract_and_verify_page_with_llm,
    parse_claim_queries_detailed,
    parse_research_plan,
    read_finding,
    redact_confidential_draft,
    reformulate_query_with_llm,
    select_links_with_llm,
    verification_token_budget,
    _extract_brief_years,
)

_FALLBACK_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "can",
    "could", "would", "should", "into", "their", "they", "them", "than", "then", "when", "where",
    "which", "while", "such", "like", "already", "being", "more", "most", "very", "also", "only",
    "does", "not", "but", "about", "over", "under", "between", "through", "show", "shows", "current",
    "currently", "significant", "critical", "measurable", "explored", "systems", "system", "approaches",
})


def _first_sentence(text: str, max_chars: int = 175) -> str:
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    lead = parts[0] if parts else (text or "").strip()
    return sanitize_passage(lead, max_chars=max_chars)


def render_evidence_dossier(
    snapshots: Sequence[EvidenceSnapshot],
    *,
    max_chars: int = DEFAULT_MAX_RENDER_CHARS,
    full_passage_limit: int = 12,
) -> str:
    """Two-tier evidence renderer: full passages for primary verified records, compact 1-liners for overflow."""
    if not snapshots:
        return ""
    priority = {"contradicts": 0, "supports": 1, "context": 2, "unresolved": 3}
    ranked_ids: list[tuple[int, int, int, int, str]] = []
    seq = 0
    for snap in snapshots:
        for rec in snap.records:
            ranked_ids.append(
                (priority.get(rec.stance, 3), rec.authority_tier, -_date_sort_key(rec.date), seq, rec.id)
            )
            seq += 1
    ranked_ids.sort()
    full_ids = {rid for _, _, _, _, rid in ranked_ids[:full_passage_limit]}
    all_ids = {rid for _, _, _, _, rid in ranked_ids}
    compact_ids = all_ids - full_ids

    rendered = "\n\n".join(snap.render(compact_ids=compact_ids) for snap in snapshots)
    if len(rendered) <= max_chars:
        return rendered
    rendered = "\n\n".join(snap.render(compact_ids=all_ids) for snap in snapshots)
    if len(rendered) <= max_chars:
        return rendered
    return rendered[: max_chars - 1].rsplit("\n", 1)[0] + "\n…"


def summarize_dossier_for_planner(snapshots: Sequence[EvidenceSnapshot]) -> str:
    """Compact summary of already-researched questions, record facts, one-sided flags, and failed attempts."""
    if not snapshots:
        return ""
    covered_lines: list[str] = []
    failed_lines: list[str] = []
    for idx, snap in enumerate(snapshots, start=1):
        verified = [f"{r.id}({r.stance})" for r in snap.records if r.stance in _VERIFIED_STANCES]
        if not snap.records and not snap.finding:
            reason = snap.gaps[0] if snap.gaps else "no usable public sources"
            failed_lines.append(f"- {snap.claim} ({reason[:140]})")
            continue
        status = ", ".join(verified) if verified else "no verified source"
        if snap.is_one_sided:
            status += "; ONE-SIDED: needs counter-evidence"
        summary = snap.finding or (snap.gaps[0] if snap.gaps else "unverified")
        covered_lines.append(f"{idx}. {snap.claim} [{status}] — {summary[:200]}")
        for rec in snap.records[:4]:
            lead = _first_sentence(rec.passage, max_chars=120)
            covered_lines.append(f"   - [{rec.id}] ({rec.stance}, {rec.publisher}): {lead}")
    out: list[str] = []
    if covered_lines:
        out.append("Existing research dossier already provided to writers:\n" + "\n".join(covered_lines))
    if failed_lines:
        out.append(
            "Already checked / yielded no public sources (do NOT repeat or re-search these claims):\n"
            + "\n".join(failed_lines)
        )
    return "\n\n".join(out)


def _sources(fetcher, query, notify, gaps, request, *, limit: int = 2):
    try:
        if isinstance(fetcher, PublicWebFetcher):
            yield from fetcher.iter_sources(query, limit=limit, on_read=lambda url: notify("reading", url=url),
                                            on_hits=request.finish)
        else:
            items = fetcher.search_and_read(query, limit=limit)
            request.finish(SearchHit(url=item.get("url", ""), title=item.get("title", ""),
                                     snippet=item.get("passage", "")) for item in items)
            yield from items
    except Exception as exc:
        request.finish(error=str(exc) or type(exc).__name__)
        gaps.append(f"Search failed for '{query}': {exc}")


def _record_from_item(
    eid: str,
    claim: str,
    query: str,
    item: dict[str, Any],
    seen_urls: set[str],
    seen_passages: list[str],
    existing_records: Sequence[EvidenceRecord] = (),
) -> EvidenceRecord | None:
    url = str(item.get("url") or "").strip()
    canon = str(item.get("canonical_url") or canonicalize_url(url) or url)
    if not url or url in seen_urls or (canon and canon in seen_urls):
        return None
    tier = int(item.get("authority_tier") or host_authority_tier(url, claim))
    tables = tuple(item.get("tables") or ())
    passage = _extract_relevant_passage(
        str(item.get("passage") or ""),
        claim,
        query=query,
        tables=tables,
        authority_tier=tier,
    )
    decision = evaluate_extracted_result(url, passage, claim, query, seen_passages, existing_records)
    if decision.action == "drop":
        return None
    seen_urls.add(url)
    if canon:
        seen_urls.add(canon)
    seen_passages.append(passage)
    raw_stance = item.get("stance")
    stance = raw_stance if raw_stance in ("supports", "contradicts", "context", "unresolved") else "unresolved"
    return EvidenceRecord(
        id=eid,
        claim=claim,
        url=url,
        publisher=str(item.get("publisher") or urlsplit(url).netloc or "Public source").strip(),
        passage=passage,
        date=str(item.get("date") or "").strip(),
        stance=stance,
        limitations=str(item.get("limitations") or "").strip(),
        title=sanitize_passage(str(item.get("title") or ""), 180),
        authority_tier=tier,
        canonical_url=canon,
    )


def run_research(
    claim_query: ClaimQuery,
    fetcher: SourceFetcher,
    *,
    snapshot_id: str = "v1",
    confidential_text: str = "",
    public_text: str = "",
    max_records: int = 4,
    start_index: int = 1,
    seen_urls: set[str] | None = None,
    seen_passages: list[str] | None = None,
    on_activity: Callable[..., None] | None = None,
) -> EvidenceSnapshot:
    """Execute support + counter queries with balanced quota, filter junk, and freeze one snapshot."""
    guard = ConfidentialityGuard(confidential_text, public_text)
    queries_to_run: list[tuple[str, str]] = []
    gaps: list[str] = []

    for label, q in (("support", claim_query.support_query), ("counter", claim_query.counter_query)):
        if guard.has_leak(q) or contains_confidential_leak(q, confidential_text, public_text):
            gaps.append(f"Skipped {label} query because it referenced confidential notes.")
        else:
            queries_to_run.append((label, q))

    records: list[EvidenceRecord] = []
    seen_url_set = seen_urls if seen_urls is not None else set()
    seen_passage_list = seen_passages if seen_passages is not None else []
    executed_queries: list[str] = []

    def notify(stage, **fields):
        if on_activity:
            on_activity(stage=stage, recorded=isinstance(fetcher, ReplayFetcher), **fields)

    for q_idx, (purpose, query) in enumerate(queries_to_run):
        if len(records) >= max_records:
            break
        remaining_queries = len(queries_to_run) - q_idx
        remaining_slots = max_records - len(records)
        query_cap = max(1, remaining_slots // remaining_queries)
        added_for_query = 0
        executed_queries.append(query)
        request = SearchRequest(on_activity, query, purpose, question_ids=claim_query.writer_question_ids,
                                recorded=isinstance(fetcher, ReplayFetcher))
        found = False
        gap_count = len(gaps)
        for item in _sources(fetcher, query, notify, gaps, request, limit=max(query_cap * 2, 2)):
            found = True
            if added_for_query >= query_cap or len(records) >= max_records:
                break
            rec = _record_from_item(
                f"E{start_index + len(records)}",
                claim_query.claim,
                query,
                item,
                seen_url_set,
                seen_passage_list,
                records,
            )
            if rec is None:
                continue
            records.append(rec)
            added_for_query += 1
            notify("passage", record=asdict(records[-1]))
            if added_for_query >= query_cap or len(records) >= max_records:
                break
        if not found and len(gaps) == gap_count:
            gaps.append(f"No public sources found for '{query}'.")

    if not records and not gaps:
        gaps.append("Public web search returned no usable primary passages.")

    return EvidenceSnapshot(
        snapshot_id=snapshot_id,
        claim=claim_query.claim,
        falsification=claim_query.falsification,
        queries=executed_queries,
        records=records,
        gaps=gaps,
    )


def _fallback_query_from_claim(claim: str, prior_queries: Sequence[str]) -> str:
    """Build a short 3-4 keyword fallback query from a claim when page-1 queries yielded all-irrelevant junk."""
    cleaned = re.sub(r"(?<=[A-Za-z])[-–—](?=[A-Za-z])", " ", claim or "")
    words = re.findall(r"[A-Za-z0-9]+", cleaned)
    keywords: list[str] = []
    seen: set[str] = set()
    for w in words:
        wl = w.lower()
        if (len(wl) < 3 and not (len(w) == 2 and w.isupper())) or wl in _FALLBACK_STOPWORDS or wl in seen:
            continue
        seen.add(wl)
        keywords.append(w)
        if len(keywords) >= 4:
            break
    candidate = " ".join(keywords)
    prior_norm = {" ".join(q.split()).lower() for q in prior_queries}
    if not candidate or candidate.lower() in prior_norm:
        return ""
    return candidate


def _paced_searxng_search(
    fetcher: PublicWebFetcher,
    search_jobs: Sequence[tuple[int, str, str]],
    url_limit_per_query: int,
    *,
    max_workers: int,
    wave_deadline: float,
    stop_event: Any,
    claim_queries: Sequence[ClaimQuery],
    on_activity: Callable[..., None] | None,
) -> tuple[dict[tuple[int, str], list[SearchHit]], dict[tuple[int, str], str]]:
    """Run SearXNG queries with cache hits served immediately and live calls paced in batches of 2."""
    search_results: dict[tuple[int, str], list[SearchHit]] = {}
    search_errors: dict[tuple[int, str], str] = {}
    if not search_jobs:
        return search_results, search_errors

    use_mocked_urls = "_search_urls" in fetcher.__dict__
    live_jobs: list[tuple[int, str, str]] = []
    for job in search_jobs:
        q_idx, purpose, q_text = job
        cached_hits = (
            None
            if use_mocked_urls
            else (fetcher.get_cached_search_hits(q_text, url_limit_per_query) if hasattr(fetcher, "get_cached_search_hits") else None)
        )
        if cached_hits is not None:
            request = SearchRequest(on_activity, q_text, purpose, cache_hit=True,
                                    question_ids=claim_queries[q_idx].writer_question_ids)
            request.finish(cached_hits)
            search_results[(q_idx, purpose)] = cached_hits
        else:
            live_jobs.append(job)

    batch_size = min(max_workers, max(1, getattr(fetcher, "search_batch_size", 2)))
    pause_s = max(0.0, float(getattr(fetcher, "search_pause_s", 1.5)))
    for start in range(0, len(live_jobs), batch_size):
        if stop_event is not None and stop_event.is_set():
            break
        chunk = live_jobs[start : start + batch_size]
        pool = ThreadPoolExecutor(max_workers=len(chunk))
        try:
            futs = {}
            for q_idx, purpose, q_text in chunk:
                if stop_event is not None and stop_event.is_set():
                    break
                request = SearchRequest(on_activity, q_text, purpose, question_ids=claim_queries[q_idx].writer_question_ids)
                futs[pool.submit(fetcher.search_hits, q_text, url_limit_per_query)] = (q_idx, purpose, q_text, request)
            for fut in as_completed(futs, timeout=max(8.0, wave_deadline)):
                q_idx, purpose, q_text, request = futs[fut]
                try:
                    hits = fut.result()
                except Exception as exc:
                    error = str(exc) or type(exc).__name__
                    search_errors[(q_idx, purpose)] = error
                    request.finish(error=error)
                else:
                    search_results[(q_idx, purpose)] = hits
                    request.finish(hits, note=fetcher.search_note(q_text) if not hits else "")
        except TimeoutError:
            for q_idx, purpose, _q_text, request in futs.values():
                if (q_idx, purpose) not in search_results and (q_idx, purpose) not in search_errors:
                    search_errors[(q_idx, purpose)] = "Search timed out."
                    request.finish(error="Search timed out.")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if start + batch_size < len(live_jobs) and pause_s > 0:
            if stop_event is not None:
                if stop_event.wait(pause_s):
                    break
            else:
                time.sleep(pause_s)

    return search_results, search_errors


def run_research_batch(
    claim_queries: Sequence[ClaimQuery],
    fetcher: SourceFetcher,
    *,
    snapshot_id: str = "v1",
    phase: str = "upfront",
    confidential_text: str = "",
    public_text: str = "",
    total_budget: int = 16,
    per_question_base: int = 4,
    per_question_max: int = 6,
    start_index: int = 1,
    seen_urls: set[str] | None = None,
    seen_passages: list[str] | None = None,
    fetched_cache: dict[str, dict[str, Any]] | None = None,
    on_activity: Callable[..., None] | None = None,
    stop_event: Any = None,
    max_workers: int = 8,
    wave_deadline: float = 12.0,
    link_selector_llm: ResearchLLM | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> tuple[list[EvidenceSnapshot], dict[int, list[tuple[str, str, str]]]]:
    """Run all planned questions in parallel (SearXNG wave -> Gate 1 triage -> fetch wave -> Gate 2/3 extract)."""
    if not claim_queries or total_budget <= 0:
        return [], {}

    seen_url_set = seen_urls if seen_urls is not None else set()
    seen_passage_list = seen_passages if seen_passages is not None else []
    n_questions = len(claim_queries)
    per_q_cap = min(per_question_max, max(2, per_question_base))
    if n_questions * per_q_cap > total_budget:
        raw_cap = max(1, total_budget // n_questions)
        per_q_cap = max(2, (raw_cap // 2) * 2) if raw_cap >= 4 else raw_cap

    if not isinstance(fetcher, PublicWebFetcher):
        snapshots: list[EvidenceSnapshot] = []
        next_eid = start_index
        remaining = total_budget
        search_only_activity = (
            (lambda **ev: on_activity(**ev) if ev.get("stage") != "passage" else None)
            if on_activity
            else None
        )
        for q_idx, cq in enumerate(claim_queries):
            if remaining <= 0:
                break
            q_left = n_questions - q_idx
            cap = min(per_question_max, max(1, remaining // q_left))
            snap = run_research(
                cq,
                fetcher,
                snapshot_id=snapshot_id,
                confidential_text=confidential_text,
                public_text=public_text,
                max_records=cap,
                start_index=next_eid,
                seen_urls=seen_url_set,
                seen_passages=seen_passage_list,
                on_activity=search_only_activity,
            )
            snap = replace(snap, phase=phase)
            next_eid += len(snap.records)
            remaining -= len(snap.records)
            snapshots.append(snap)
        return snapshots, {}

    def notify(stage, **fields):
        if on_activity:
            on_activity(stage=stage, recorded=False, **fields)

    guard = ConfidentialityGuard(confidential_text, public_text)
    per_q_queries: list[list[tuple[str, str]]] = []
    per_q_gaps: list[list[str]] = [[] for _ in claim_queries]
    per_q_executed: list[list[str]] = [[] for _ in claim_queries]
    search_jobs: list[tuple[int, str, str]] = []
    privacy_blocks = 0
    for q_idx, cq in enumerate(claim_queries):
        q_list: list[tuple[str, str]] = []
        for purpose, q_text in (("support", cq.support_query), ("counter", cq.counter_query)):
            if guard.has_leak(q_text) or contains_confidential_leak(q_text, confidential_text, public_text):
                privacy_blocks += 1
                per_q_gaps[q_idx].append(f"Skipped {purpose} query because it referenced confidential notes.")
            else:
                q_list.append((purpose, q_text))
                per_q_executed[q_idx].append(q_text)
                search_jobs.append((q_idx, purpose, q_text))
        per_q_queries.append(q_list)

    url_limit_per_query = max(per_question_max * 3, 12)
    search_results, search_errors = _paced_searxng_search(
        fetcher,
        search_jobs,
        url_limit_per_query,
        max_workers=max_workers,
        wave_deadline=wave_deadline,
        stop_event=stop_event,
        claim_queries=claim_queries,
        on_activity=on_activity,
    )

    for (q_idx, purpose), err in search_errors.items():
        q_text = next((q for p, q in per_q_queries[q_idx] if p == purpose), "")
        per_q_gaps[q_idx].append(f"Search failed for '{q_text}': {err}")

    # Gate 1: Pre-fetch SERP triage (deterministic per-hit decision + optional Gemini/Judge link check).
    cooldown_hosts = fetcher.get_cooldown_hosts() if hasattr(fetcher, "get_cooldown_hosts") else set()
    triaged_slots: dict[tuple[int, str], list[SearchHit]] = {}
    serp_drops: dict[str, int] = {}
    planned_unique: set[str] = set(seen_url_set)

    for q_idx, q_list in enumerate(per_q_queries):
        cq = claim_queries[q_idx]
        n_q = max(1, len(q_list))
        per_slot = max(1, per_q_cap // n_q)
        overfetch = max(per_slot * 2, 4)
        for purpose, q_text in q_list:
            hits = search_results.get((q_idx, purpose), [])
            if not hits and (q_idx, purpose) not in search_errors:
                diag = fetcher.pop_search_note(q_text) if hasattr(fetcher, "pop_search_note") else ""
                suffix = f" ({diag})" if diag else ""
                per_q_gaps[q_idx].append(f"No public sources found for '{q_text}'{suffix}.")
                triaged_slots[(q_idx, purpose)] = []
                continue
            decisions = triage_serp_hits(
                hits,
                cq.claim,
                q_text,
                seen_urls=planned_unique,
                cooldown_hosts=cooldown_hosts,
                max_per_domain=max(2, per_slot),
                fetch_limit=overfetch,
            )
            ranked_hits: list[SearchHit] = []
            for hit, dec in decisions:
                if dec.action == "drop":
                    serp_drops[dec.reason_code] = serp_drops.get(dec.reason_code, 0) + 1
                else:
                    ranked_hits.append(hit)
            triaged_slots[(q_idx, purpose)] = ranked_hits

    # Optional Gemini/Judge link picker over the Gate-1 passing hits (1 compact call).
    llm_link_tokens = 0
    llm_picks: dict[tuple[int, str], list[int]] = {}
    if link_selector_llm is not None:
        llm_picks, llm_link_tokens = select_links_with_llm(
            link_selector_llm,
            claim_queries,
            triaged_slots,
            max_per_slot=max(3, per_q_cap),
            stop_event=stop_event,
        )

    wave1_urls: list[str] = []
    per_q_primary: list[dict[str, list[tuple[str, str]]]] = [{} for _ in claim_queries]
    overflow_urls: dict[int, list[tuple[str, str, str]]] = {i: [] for i in range(n_questions)}

    for q_idx, q_list in enumerate(per_q_queries):
        n_q = max(1, len(q_list))
        per_slot = max(1, per_q_cap // n_q)
        overfetch = max(per_slot * 2, 4)
        for purpose, q_text in q_list:
            hits = triaged_slots.get((q_idx, purpose), [])
            raw_hits = search_results.get((q_idx, purpose), [])
            if (q_idx, purpose) in llm_picks:
                pick_idxs = llm_picks[(q_idx, purpose)]
                ordered = [hits[i] for i in pick_idxs if 0 <= i < len(hits)]
                # Keep unpicked hits as overflow backup (never dropped permanently in case picked links 403).
                ordered.extend(h for i, h in enumerate(hits) if i not in set(pick_idxs))
            else:
                ordered = hits

            chosen: list[tuple[str, str]] = []
            skipped_dup = 0
            for hit in ordered:
                u = hit.url
                canon = hit.canonical_url or canonicalize_url(u)
                if u in planned_unique or (canon and canon in planned_unique):
                    skipped_dup += 1
                    continue
                if len(chosen) < overfetch:
                    planned_unique.add(u)
                    if canon:
                        planned_unique.add(canon)
                    chosen.append((q_text, u))
                    wave1_urls.append(u)
                else:
                    overflow_urls[q_idx].append((purpose, q_text, u))
            if raw_hits and not chosen and (q_idx, purpose) not in search_errors:
                per_q_gaps[q_idx].append(
                    f"All {len(raw_hits)} search hits for '{q_text}' were filtered or duplicated ({skipped_dup} duplicates)."
                )
            per_q_primary[q_idx][purpose] = chosen

    # Wave B: parallel SSRF-safe fetch + local HTML stripping.
    cache = fetched_cache if fetched_cache is not None else {}
    uncached_wave1 = [u for u in wave1_urls if u not in cache]
    fetched_pages = dict(cache)
    if uncached_wave1 and not (stop_event is not None and stop_event.is_set()):
        newly_fetched = fetcher.fetch_urls_parallel(
            uncached_wave1,
            max_workers=max_workers,
            wave_deadline=wave_deadline,
            stop_event=stop_event,
            on_read=lambda url: notify("reading", url=url),
        )
        fetched_pages.update(newly_fetched)
        cache.update(newly_fetched)

    # Assemble balanced per-question records in deterministic order.
    per_q_records: list[list[EvidenceRecord]] = [[] for _ in claim_queries]
    next_eid = start_index
    total_added = 0

    for q_idx, cq in enumerate(claim_queries):
        q_list = per_q_queries[q_idx]
        q_left = n_questions - q_idx
        q_budget = min(per_q_cap, max(1, (total_budget - total_added) // q_left)) if total_added < total_budget else 0
        unused_fetched: list[tuple[str, str, str]] = []
        for slot_idx, (purpose, q_text) in enumerate(q_list):
            if total_added >= total_budget or len(per_q_records[q_idx]) >= q_budget:
                break
            rem_q = len(q_list) - slot_idx
            rem_slots = min(q_budget - len(per_q_records[q_idx]), total_budget - total_added)
            query_cap = max(1, rem_slots // rem_q)
            added_here = 0
            for _qt, url in per_q_primary[q_idx].get(purpose, []):
                if added_here >= query_cap or total_added >= total_budget:
                    if url not in seen_url_set and url in fetched_pages:
                        unused_fetched.append((purpose, q_text, url))
                    continue
                item = fetched_pages.get(url)
                if item is None:
                    continue
                rec = _record_from_item(
                    f"E{next_eid}",
                    cq.claim,
                    q_text,
                    item,
                    seen_url_set,
                    seen_passage_list,
                    per_q_records[q_idx],
                )
                if rec is None:
                    continue
                per_q_records[q_idx].append(rec)
                next_eid += 1
                total_added += 1
                added_here += 1
        if unused_fetched:
            overflow_urls[q_idx] = unused_fetched + overflow_urls[q_idx]

    # Micro-scaling noise recovery top-up for questions that got < 2 usable passages.
    if total_added < total_budget:
        topup_urls: list[str] = []
        topup_map: dict[int, list[tuple[str, str]]] = {}
        for q_idx in range(n_questions):
            if len(per_q_records[q_idx]) >= min(2, per_q_cap):
                continue
            ov = overflow_urls.get(q_idx) or []
            if not ov:
                continue
            take = ov[:4]
            overflow_urls[q_idx] = ov[4:]
            topup_map[q_idx] = [(q_text, u) for _purpose, q_text, u in take]
            topup_urls.extend(u for _purpose, _qt, u in take)
        if topup_urls:
            uncached_topup = [u for u in topup_urls if u not in cache]
            extra_pages = dict(cache)
            if uncached_topup:
                newly_fetched = fetcher.fetch_urls_parallel(
                    uncached_topup,
                    max_workers=max_workers,
                    wave_deadline=min(wave_deadline, 8.0),
                    stop_event=stop_event,
                    on_read=lambda url: notify("reading", url=url),
                )
                extra_pages.update(newly_fetched)
                cache.update(newly_fetched)
            for q_idx, pairs in topup_map.items():
                cq = claim_queries[q_idx]
                for q_text, url in pairs:
                    if len(per_q_records[q_idx]) >= per_q_cap or total_added >= total_budget:
                        break
                    item = extra_pages.get(url)
                    if item is None:
                        continue
                    rec = _record_from_item(
                        f"E{next_eid}",
                        cq.claim,
                        q_text,
                        item,
                        seen_url_set,
                        seen_passage_list,
                        per_q_records[q_idx],
                    )
                    if rec is None:
                        continue
                    per_q_records[q_idx].append(rec)
                    next_eid += 1
                    total_added += 1

    if telemetry_out is not None:
        telemetry_out.update({
            "privacy_blocks": privacy_blocks,
            "serp_drops": serp_drops,
            "urls_fetched": len(uncached_wave1),
            "llm_link_tokens": llm_link_tokens,
        })

    snapshots = []
    for q_idx, cq in enumerate(claim_queries):
        gaps = list(per_q_gaps[q_idx])
        if not per_q_records[q_idx] and not gaps:
            gaps.append("Public web search returned no usable primary passages.")
        snapshots.append(
            EvidenceSnapshot(
                snapshot_id=snapshot_id,
                claim=cq.claim,
                falsification=cq.falsification,
                queries=list(per_q_executed[q_idx]),
                records=per_q_records[q_idx],
                gaps=gaps,
                phase=phase,
            )
        )
    return snapshots, overflow_urls


def _refinement_hits(fetcher, query, limit, page, question_ids, on_activity):
    request = SearchRequest(on_activity, query, "refinement", question_ids=question_ids, page=page)
    try:
        hits = fetcher.search_hits(query, limit, pageno=page)
    except Exception as exc:
        request.finish(error=str(exc) or type(exc).__name__)
        return []
    request.finish(hits, note=fetcher.search_note(query) if not hits else "")
    return hits


def expand_research_snapshots(
    snapshots: Sequence[EvidenceSnapshot],
    overflow_urls: dict[int, list[tuple[str, str, str]]],
    fetcher: SourceFetcher,
    *,
    remaining_budget: int,
    per_question_max: int = 6,
    start_index: int = 1,
    seen_urls: set[str] | None = None,
    seen_passages: list[str] | None = None,
    fetched_cache: dict[str, dict[str, Any]] | None = None,
    stop_event: Any = None,
    max_workers: int = 8,
    confidential_text: str = "",
    public_text: str = "",
    reformulate_llm: ResearchLLM | None = None,
    current_year: int | None = None,
    allowed_years: set[int] | None = None,
    tokens_out: list[int] | None = None,
    claim_queries: Sequence[ClaimQuery] = (),
    on_activity: Callable[..., None] | None = None,
) -> dict[int, list[EvidenceRecord]]:
    """Wave-2 bounded expansion: side-aware refill for ONE_SIDED, overflow/page-2, or LLM query reformulation."""
    if remaining_budget <= 0 or not isinstance(fetcher, PublicWebFetcher):
        return {}
    if stop_event is not None and stop_event.is_set():
        return {}
    seen_url_set = seen_urls if seen_urls is not None else set()
    seen_passage_list = seen_passages if seen_passages is not None else []
    cache = fetched_cache if fetched_cache is not None else {}
    guard = ConfidentialityGuard(confidential_text, public_text)

    targets: dict[int, tuple[int, list[tuple[str, str]]]] = {}
    fetch_list: list[str] = []
    fallback_searches: list[tuple[int, int, str, int]] = []  # (q_idx, want, query, pageno)

    for q_idx, snap in enumerate(snapshots):
        if len(snap.records) >= per_question_max:
            continue
        verified_count = sum(1 for r in snap.records if r.stance in _VERIFIED_STANCES)
        needs_noise_recovery = verified_count < 2
        needs_conflict_depth = snap.has_conflict and len(snap.records) < per_question_max
        needs_balance = snap.is_one_sided and len(snap.records) < per_question_max
        if not (needs_noise_recovery or needs_conflict_depth or needs_balance):
            continue

        want = min(2, per_question_max - len(snap.records))
        ov = list(overflow_urls.get(q_idx) or [])

        # For ONE_SIDED snapshots, prioritize overflow URLs from the missing side (e.g., counter).
        if needs_balance and snap.missing_side and ov:
            missing_side = snap.missing_side
            side_matches = [entry for entry in ov if entry[0] == missing_side]
            if side_matches:
                take = side_matches[: max(want * 2, 3)]
                taken_set = set(take)
                overflow_urls[q_idx] = [entry for entry in ov if entry not in taken_set]
                targets[q_idx] = (want, [(q_text, u) for _p, q_text, u in take])
                fetch_list.extend(u for _p, _qt, u in take)
                continue

        if ov and not needs_balance:
            take = ov[: max(want * 2, 3)]
            overflow_urls[q_idx] = ov[len(take) :]
            targets[q_idx] = (want, [(q_text, u) for _purpose, q_text, u in take])
            fetch_list.extend(u for _purpose, _qt, u in take)
        elif len(fallback_searches) < 2:
            if needs_balance and snap.queries and fetcher.searxng_url:
                # Target page 2 of the missing side's query (index 1 for counter, index 0 for support).
                q_choice = snap.queries[1] if (snap.missing_side == "counter" and len(snap.queries) > 1) else snap.queries[0]
                fallback_searches.append((q_idx, want, q_choice, 2))
            elif verified_count >= 1 and snap.queries and fetcher.searxng_url:
                fallback_searches.append((q_idx, want, snap.queries[0], 2))
            elif verified_count == 0:
                fb_q = ""
                if reformulate_llm is not None:
                    fb_q, used = reformulate_query_with_llm(
                        reformulate_llm,
                        snap.claim,
                        snap.falsification,
                        snap.queries,
                        snap.gaps,
                        current_year=current_year,
                        allowed_years=allowed_years,
                        stop_event=stop_event,
                    )
                    if tokens_out is not None:
                        tokens_out.append(used)
                if not fb_q:
                    fb_q = _fallback_query_from_claim(snap.claim, snap.queries)
                if fb_q and not (guard.has_leak(fb_q) or contains_confidential_leak(fb_q, confidential_text, public_text)):
                    fallback_searches.append((q_idx, want, fb_q, 1))

    if fallback_searches:
        pause_s = max(0.0, float(getattr(fetcher, "search_pause_s", 1.5)))
        for idx, (q_idx, want, fb_query, pageno) in enumerate(fallback_searches):
            if stop_event is not None and stop_event.is_set():
                break
            if idx > 0 and pause_s > 0:
                if stop_event is not None:
                    if stop_event.wait(pause_s):
                        break
                else:
                    time.sleep(pause_s)
            refs = claim_queries[q_idx].writer_question_ids if q_idx < len(claim_queries) else ()
            fb_hits = _refinement_hits(fetcher, fb_query, max(want * 3, 6), pageno, refs, on_activity)
            fresh = [
                h.url
                for h in fb_hits
                if h.url not in seen_url_set and (not h.canonical_url or h.canonical_url not in seen_url_set)
            ][: max(want * 2, 4)]
            if fresh:
                targets[q_idx] = (want, [(fb_query, u) for u in fresh])
                fetch_list.extend(fresh)

    if not fetch_list:
        return {}
    uncached = [u for u in fetch_list if u not in cache]
    pages = dict(cache)
    if uncached and not (stop_event is not None and stop_event.is_set()):
        newly_fetched = fetcher.fetch_urls_parallel(
            uncached,
            max_workers=max_workers,
            wave_deadline=8.0,
            stop_event=stop_event,
        )
        pages.update(newly_fetched)
        cache.update(newly_fetched)

    additions: dict[int, list[EvidenceRecord]] = {}
    next_eid = start_index
    added_total = 0
    for q_idx, (want, pairs) in targets.items():
        snap = snapshots[q_idx]
        recs: list[EvidenceRecord] = []
        existing = list(snap.records)
        for q_text, url in pairs:
            if len(recs) >= want or added_total >= remaining_budget:
                break
            item = pages.get(url)
            if item is None:
                continue
            rec = _record_from_item(f"E{next_eid}", snap.claim, q_text, item, seen_url_set, seen_passage_list, existing)
            if rec is None:
                continue
            recs.append(rec)
            existing.append(rec)
            next_eid += 1
            added_total += 1
        if recs:
            additions[q_idx] = recs
    return additions


# ---------------------------------------------------------------------------
# Stateful ResearchAgent (Supports Gemini/Judge Per-Page & Local Writer Fallback)
# ---------------------------------------------------------------------------


class ResearchAgent:
    """Bounded, anti-noise research coordinator decoupled from `Solver`."""

    def __init__(
        self,
        llm: ResearchLLM,
        fetcher: SourceFetcher,
        *,
        phase_deadline_s: float = 35.0,
        max_workers: int = 8,
    ) -> None:
        self.llm = llm
        self.fetcher = fetcher
        self.phase_deadline_s = max(5.0, float(phase_deadline_s))
        self.max_workers = max(1, int(max_workers))

    @staticmethod
    def _match_claim_origin(claim_query: ClaimQuery, candidates: Sequence[Any]) -> dict[str, Any]:
        origin: dict[str, Any] = {}
        if not candidates:
            return origin
        for quote in (claim_query.draft_quote, claim_query.claim):
            if not quote.strip():
                continue
            pattern = r"\s+".join(re.escape(word) for word in quote.split())
            for candidate in candidates[:2]:
                match = re.search(pattern, candidate.text, re.IGNORECASE)
                if match:
                    return {"draft": candidate.id, "quote": match.group()}
        return origin

    def _call_json_with_repair(
        self,
        prompt: str,
        parser_fn: Callable[[str], Any],
        *,
        max_tokens: int,
        stop_event: Any = None,
        repair_hint: str = "Return ONLY valid compact JSON matching the requested schema.",
    ) -> tuple[Any, str, int, bool]:
        raw, used, cut = self.llm.generate_text(prompt, max_tokens=max_tokens, stop_event=stop_event)
        parsed = parser_fn(raw)
        if parsed is not None:
            return parsed, raw, used, cut
        if getattr(self.llm, "allow_repair_retry", False):
            repair_prompt = (
                f"{prompt}\n\n"
                f"Previous output was invalid or truncated. {repair_hint} No markdown fences or commentary."
            )
            raw2, used2, cut2 = self.llm.generate_text(repair_prompt, max_tokens=min(max_tokens + 160, 1024), stop_event=stop_event)
            parsed2 = parser_fn(raw2)
            return parsed2, raw2, used + used2, cut2
        return None, raw, used, cut

    def _verify_snapshot_batched(
        self,
        snap: EvidenceSnapshot,
        *,
        prefix: str = "",
        max_tokens: int = 1024,
        stop_event: Any = None,
    ) -> tuple[EvidenceSnapshot, dict[str, Any] | None, int]:
        """Gate 4 (local writer path): record-scaled verification that fails closed on truncation/parse error."""
        budget = verification_token_budget(len(snap.records), max_tokens=max_tokens)
        f_prompt = build_verification_prompt(snap.claim, snap.records, prefix=prefix)
        assessment, _raw, used, cut = self._call_json_with_repair(
            f_prompt,
            lambda txt: read_finding(txt, snap.records),
            max_tokens=budget,
            stop_event=stop_event,
            repair_hint='Return ONLY compact JSON with keys "stances", "limitations", "finding", "revision", "sources".',
        )
        if assessment is not None and not cut:
            return apply_finding(snap, assessment), assessment, used
        if assessment is not None:
            return apply_finding(snap, assessment), assessment, used
        # Fail closed on real backends: do not leak raw unverified passages into writers' KV prefix.
        if getattr(self.llm, "allow_repair_retry", False):
            gaps = list(snap.gaps) + ["Verification failed or truncated; withheld unverified passages."]
            return (
                EvidenceSnapshot(
                    snapshot_id=snap.snapshot_id,
                    claim=snap.claim,
                    falsification=snap.falsification,
                    queries=list(snap.queries),
                    records=[],
                    gaps=gaps,
                    finding="Retrieved pages could not be verified cleanly.",
                    phase=snap.phase,
                ),
                None,
                used,
            )
        return snap, None, used

    def _extract_pages_parallel_llm(
        self,
        jobs: Sequence[tuple[int, str, str, dict[str, Any]]],
        claim_queries: Sequence[ClaimQuery],
        *,
        stop_event: Any = None,
    ) -> tuple[dict[tuple[int, str], dict[str, Any]], int]:
        """Run Gemini / Judge per-page extract + keep/drop decision concurrently on stripped HTML."""
        if not jobs:
            return {}, 0
        results: dict[tuple[int, str], dict[str, Any]] = {}
        total_tokens = 0
        llm_cap = max(1, int(getattr(self.llm, "max_concurrency", self.max_workers)))
        workers = max(1, min(self.max_workers, llm_cap, len(jobs)))

        def _one(job: tuple[int, str, str, dict[str, Any]]):
            q_idx, _purpose, url, item = job
            cq = claim_queries[q_idx]
            stripped = str(item.get("stripped_text") or item.get("passage") or "")
            verdict, toks = extract_and_verify_page_with_llm(
                self.llm,
                cq.claim,
                cq.falsification,
                stripped,
                title=str(item.get("title") or ""),
                publisher=str(item.get("publisher") or ""),
                date=str(item.get("date") or ""),
                url=url,
                stop_event=stop_event,
            )
            return (q_idx, url), verdict, toks

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_one, j) for j in jobs]
            for fut in as_completed(futs):
                if stop_event is not None and stop_event.is_set():
                    raise RunCancelled("Run stopped.")
                try:
                    key, verdict, toks = fut.result()
                    total_tokens += toks
                    if verdict is not None:
                        results[key] = verdict
                except RunCancelled:
                    raise
                except Exception:
                    continue
        return results, total_tokens

    def _run_parallel_llm_pipeline(
        self,
        claim_queries: Sequence[ClaimQuery],
        *,
        snapshot_id: str,
        phase: str,
        confidential_text: str,
        public_text: str,
        total_budget: int,
        per_question_base: int,
        per_question_max: int,
        start_index: int,
        seen_urls: set[str],
        seen_passages: list[str],
        origins: Sequence[dict[str, Any]],
        current_year: int | None,
        allowed_years: set[int],
        stop_event: Any,
        on_activity: Callable[..., None] | None,
        on_progress: Callable[[str], None] | None,
    ) -> tuple[list[EvidenceSnapshot], int, int, dict[str, Any]]:
        """SearXNG JSON -> Gate 1 + Gemini/Judge Link Check -> Parallel Strip -> Per-Page Extract & Decide."""
        assert isinstance(self.fetcher, PublicWebFetcher)
        fetcher = self.fetcher
        phase_deadline = time.monotonic() + self.phase_deadline_s
        tokens = 0
        single_claim = len(claim_queries) == 1
        n_questions = len(claim_queries)
        per_q_cap = min(per_question_max, max(2, per_question_base))
        if n_questions * per_q_cap > total_budget:
            raw_cap = max(1, total_budget // n_questions)
            per_q_cap = max(2, (raw_cap // 2) * 2) if raw_cap >= 4 else raw_cap

        def notify(stage, **fields):
            if on_activity:
                on_activity(stage=stage, recorded=False, **fields)

        if on_activity and single_claim:
            on_activity(
                stage="claim",
                claim=claim_queries[0].claim,
                question=claim_queries[0].falsification,
                **origins[0],
            )

        guard = ConfidentialityGuard(confidential_text, public_text)
        per_q_queries: list[list[tuple[str, str]]] = []
        per_q_gaps: list[list[str]] = [[] for _ in claim_queries]
        per_q_executed: list[list[str]] = [[] for _ in claim_queries]
        search_jobs: list[tuple[int, str, str]] = []
        privacy_blocks = 0
        for q_idx, cq in enumerate(claim_queries):
            q_list: list[tuple[str, str]] = []
            for purpose, q_text in (("support", cq.support_query), ("counter", cq.counter_query)):
                if guard.has_leak(q_text) or contains_confidential_leak(q_text, confidential_text, public_text):
                    privacy_blocks += 1
                    per_q_gaps[q_idx].append(f"Skipped {purpose} query because it referenced confidential notes.")
                else:
                    q_list.append((purpose, q_text))
                    per_q_executed[q_idx].append(q_text)
                    search_jobs.append((q_idx, purpose, q_text))
            per_q_queries.append(q_list)

        url_limit = max(per_question_max * 3, 12)
        search_results, search_errors = _paced_searxng_search(
            fetcher,
            search_jobs,
            url_limit,
            max_workers=self.max_workers,
            wave_deadline=12.0,
            stop_event=stop_event,
            claim_queries=claim_queries,
            on_activity=on_activity,
        )
        for (q_idx, purpose), err in search_errors.items():
            q_text = next((q for p, q in per_q_queries[q_idx] if p == purpose), "")
            per_q_gaps[q_idx].append(f"Search failed for '{q_text}': {err}")

        # Gate 1: local blocklist + Gemini/Judge link check on SearXNG titles & snippets.
        cooldown_hosts = fetcher.get_cooldown_hosts()
        triaged_slots: dict[tuple[int, str], list[SearchHit]] = {}
        planned_unique: set[str] = set(seen_urls)
        for q_idx, q_list in enumerate(per_q_queries):
            cq = claim_queries[q_idx]
            for purpose, q_text in q_list:
                hits = search_results.get((q_idx, purpose), [])
                if not hits and (q_idx, purpose) not in search_errors:
                    diag = fetcher.pop_search_note(q_text)
                    suffix = f" ({diag})" if diag else ""
                    per_q_gaps[q_idx].append(f"No public sources found for '{q_text}'{suffix}.")
                    triaged_slots[(q_idx, purpose)] = []
                    continue
                decisions = triage_serp_hits(
                    hits, cq.claim, q_text, seen_urls=planned_unique, cooldown_hosts=cooldown_hosts, max_per_domain=2, fetch_limit=6
                )
                triaged_slots[(q_idx, purpose)] = [h for h, d in decisions if d.action != "drop"]

        if on_progress:
            on_progress(f"Checking SearXNG links with {self.llm.mode} before fetching pages")
        llm_picks, link_toks = select_links_with_llm(
            self.llm,
            claim_queries,
            triaged_slots,
            max_per_slot=max(3, per_q_cap // 2 + 1),
            stop_event=stop_event,
        )
        tokens += link_toks

        wave1_urls: list[str] = []
        per_q_selected: list[list[tuple[str, str, str]]] = [[] for _ in claim_queries]
        overflow_urls: dict[int, list[tuple[str, str, str]]] = {i: [] for i in range(n_questions)}
        for q_idx, q_list in enumerate(per_q_queries):
            n_q = max(1, len(q_list))
            per_slot = max(1, per_q_cap // n_q)
            overfetch = max(per_slot + 1, 3)
            for purpose, q_text in q_list:
                hits = triaged_slots.get((q_idx, purpose), [])
                if (q_idx, purpose) in llm_picks:
                    picks = llm_picks[(q_idx, purpose)]
                    ordered = [hits[i] for i in picks if 0 <= i < len(hits)]
                    ordered.extend(h for i, h in enumerate(hits) if i not in set(picks))
                else:
                    ordered = hits
                picked_here = 0
                for hit in ordered:
                    u = hit.url
                    canon = hit.canonical_url or canonicalize_url(u)
                    if u in planned_unique or (canon and canon in planned_unique):
                        continue
                    if picked_here < overfetch:
                        planned_unique.add(u)
                        if canon:
                            planned_unique.add(canon)
                        per_q_selected[q_idx].append((purpose, q_text, u))
                        wave1_urls.append(u)
                        picked_here += 1
                    else:
                        overflow_urls[q_idx].append((purpose, q_text, u))

        # Fetch + locally strip HTML in parallel.
        fetched_pages = fetcher.fetch_urls_parallel(
            wave1_urls,
            max_workers=self.max_workers,
            wave_deadline=12.0,
            stop_event=stop_event,
            on_read=lambda url: notify("reading", url=url),
        )

        # Parallel per-page Gemini/Judge extract + keep/drop decision (with deterministic verbatim grounding).
        if on_progress:
            on_progress(f"Extracting and verifying {len(fetched_pages)} stripped pages in parallel ({self.llm.mode})")
        extract_jobs: list[tuple[int, str, str, dict[str, Any]]] = []
        for q_idx in range(n_questions):
            for purpose, _qt, url in per_q_selected[q_idx]:
                item = fetched_pages.get(url)
                if item is not None:
                    extract_jobs.append((q_idx, purpose, url, item))
        verdicts, ext_toks = self._extract_pages_parallel_llm(extract_jobs, claim_queries, stop_event=stop_event)
        tokens += ext_toks

        # Build verified, deduplicated EvidenceSnapshots.
        next_eid = start_index
        total_added = 0
        snapshots: list[EvidenceSnapshot] = []
        dropped_by_llm = 0

        def _assemble_records(
            q_idx: int,
            selected: Sequence[tuple[str, str, str]],
            pages: dict[str, dict[str, Any]],
            page_verdicts: dict[tuple[int, str], dict[str, Any]],
            cap: int,
            existing: list[EvidenceRecord],
        ) -> list[EvidenceRecord]:
            nonlocal next_eid, total_added, dropped_by_llm
            cq = claim_queries[q_idx]
            added: list[EvidenceRecord] = []
            # Interleave across purposes (support, counter, ...) so support pages never starve counter-evidence.
            buckets: dict[str, list[tuple[str, str, str]]] = {}
            for entry in selected:
                buckets.setdefault(entry[0], []).append(entry)
            interleaved: list[tuple[str, str, str]] = []
            keys = list(buckets.keys())
            max_len = max((len(v) for v in buckets.values()), default=0)
            for idx in range(max_len):
                for key in keys:
                    if idx < len(buckets[key]):
                        interleaved.append(buckets[key][idx])

            for _purpose, _qt, url in interleaved:
                if len(existing) + len(added) >= cap or total_added >= total_budget:
                    break
                item = pages.get(url)
                verdict = page_verdicts.get((q_idx, url))
                if item is None or verdict is None:
                    continue
                if not verdict.get("keep"):
                    dropped_by_llm += 1
                    continue
                quote = str(verdict.get("quote") or "").strip()
                canon = str(item.get("canonical_url") or canonicalize_url(url) or url)
                tier = host_authority_tier(url, cq.claim)
                if not quote or url in seen_urls or (canon and canon in seen_urls):
                    continue
                if _is_duplicate_evidence(quote, seen_passages) or is_paraphrase_duplicate(quote, tier, existing + added):
                    continue
                seen_urls.add(url)
                if canon:
                    seen_urls.add(canon)
                seen_passages.append(quote)
                rec = EvidenceRecord(
                    id=f"E{next_eid}",
                    claim=cq.claim,
                    url=url,
                    publisher=str(item.get("publisher") or _base_host(url) or "Public source"),
                    passage=quote,
                    date=str(verdict.get("date") or item.get("date") or ""),
                    stance=str(verdict.get("stance") or "context"),
                    limitations=str(verdict.get("limitations") or ""),
                    title=sanitize_passage(str(item.get("title") or ""), 180),
                    authority_tier=tier,
                    canonical_url=canon,
                )
                added.append(rec)
                next_eid += 1
                total_added += 1
            return added

        for q_idx, cq in enumerate(claim_queries):
            q_left = n_questions - q_idx
            q_cap = min(per_q_cap, max(1, (total_budget - total_added) // q_left)) if total_added < total_budget else 0
            recs = _assemble_records(q_idx, per_q_selected[q_idx], fetched_pages, verdicts, q_cap, [])
            gaps = list(per_q_gaps[q_idx])
            if not recs and not gaps:
                gaps.append("Public web search returned no verified evidence for this claim.")
            finding = self._summarize_verified_finding(cq.claim, recs)
            snapshots.append(
                EvidenceSnapshot(
                    snapshot_id=snapshot_id,
                    claim=cq.claim,
                    falsification=cq.falsification,
                    queries=list(per_q_executed[q_idx]),
                    records=recs,
                    gaps=gaps,
                    finding=finding,
                    phase=phase,
                )
            )
            if not recs and per_q_executed[q_idx]:
                fetcher.invalidate_search_cache(per_q_executed[q_idx])

        # Wave 2 (max 1 bounded refinement): ONE_SIDED missing-side fill/page-2, ALL_NOISE LLM reformulation, UNDER_EVIDENCED.
        remaining_budget = max(0, total_budget - total_added)
        if remaining_budget > 0 and time.monotonic() < phase_deadline and not (stop_event is not None and stop_event.is_set()):
            wave2_selected: dict[int, list[tuple[str, str, str]]] = {}
            wave2_urls: list[str] = []
            for q_idx, snap in enumerate(snapshots):
                if len(snap.records) >= per_question_max or remaining_budget <= 0 or time.monotonic() >= phase_deadline:
                    continue
                needs_recovery = len(snap.records) < 2
                needs_balance = snap.is_one_sided
                needs_conflict = snap.has_conflict
                if not (needs_recovery or needs_balance or needs_conflict):
                    continue
                ov = list(overflow_urls.get(q_idx) or [])
                take: list[tuple[str, str, str]] = []
                if needs_balance and snap.missing_side:
                    take = [e for e in ov if e[0] == snap.missing_side][:3]
                    if not take and snap.queries and fetcher.searxng_url:
                        q_choice = snap.queries[1] if (snap.missing_side == "counter" and len(snap.queries) > 1) else snap.queries[0]
                        p2_hits = _refinement_hits(fetcher, q_choice, 6, 2, claim_queries[q_idx].writer_question_ids, on_activity)
                        take = [
                            (snap.missing_side, q_choice, h.url)
                            for h in p2_hits
                            if h.url not in seen_urls and (not h.canonical_url or h.canonical_url not in seen_urls)
                        ][:3]
                if not take and ov and not needs_balance:
                    take = ov[:3]
                if not take and len(snap.records) == 0:
                    fb_q, r_toks = reformulate_query_with_llm(
                        self.llm,
                        snap.claim,
                        snap.falsification,
                        snap.queries,
                        snap.gaps,
                        current_year=current_year,
                        allowed_years=allowed_years,
                        stop_event=stop_event,
                    )
                    tokens += r_toks
                    if fb_q and not (guard.has_leak(fb_q) or contains_confidential_leak(fb_q, confidential_text, public_text)):
                        fb_hits = _refinement_hits(fetcher, fb_q, 6, 1, claim_queries[q_idx].writer_question_ids, on_activity)
                        take = [
                            ("support", fb_q, h.url)
                            for h in fb_hits
                            if h.url not in seen_urls and (not h.canonical_url or h.canonical_url not in seen_urls)
                        ][:3]
                if take:
                    wave2_selected[q_idx] = take
                    wave2_urls.extend(u for _p, _qt, u in take)

            if wave2_urls and time.monotonic() < phase_deadline:
                rem_s = max(1.5, phase_deadline - time.monotonic())
                extra_pages = fetcher.fetch_urls_parallel(
                    [u for u in wave2_urls if u not in fetched_pages],
                    max_workers=self.max_workers,
                    wave_deadline=min(8.0, rem_s),
                    stop_event=stop_event,
                    on_read=lambda url: notify("reading", url=url),
                )
                fetched_pages.update(extra_pages)
                w2_jobs = [
                    (q_idx, purpose, url, fetched_pages[url])
                    for q_idx, entries in wave2_selected.items()
                    for purpose, _qt, url in entries
                    if url in fetched_pages
                ]
                w2_verdicts, w2_toks = self._extract_pages_parallel_llm(w2_jobs, claim_queries, stop_event=stop_event)
                tokens += w2_toks
                for q_idx, entries in wave2_selected.items():
                    snap = snapshots[q_idx]
                    extra_recs = _assemble_records(
                        q_idx, entries, fetched_pages, w2_verdicts, per_question_max, list(snap.records)
                    )
                    if extra_recs:
                        merged = list(snap.records) + extra_recs
                        snapshots[q_idx] = replace(
                            snap,
                            records=merged,
                            finding=self._summarize_verified_finding(snap.claim, merged),
                        )

        # Emit clean atomic per-question Swarm Room blocks.
        if on_activity:
            for q_idx, (cq, snap) in enumerate(zip(claim_queries, snapshots)):
                if not single_claim:
                    on_activity(stage="claim", claim=cq.claim, question=cq.falsification, **origins[q_idx])
                for rec in snap.records:
                    on_activity(stage="passage", recorded=False, record=asdict(rec))
                outcome = (
                    ("Passages verified for drafting." if phase == "upfront" else "Passages verified for revision.")
                    if snap.has_verified_evidence
                    else "No usable public passage found."
                )
                on_activity(
                    stage="finding",
                    outcome=outcome,
                    finding=snap.finding,
                    sources=[r.id for r in snap.records if r.stance in _VERIFIED_STANCES],
                    gaps=snap.gaps,
                )

        telemetry = {
            "research_llm": self.llm.mode,
            "privacy_blocks": privacy_blocks,
            "urls_fetched": len(fetched_pages),
            "dropped_by_llm": dropped_by_llm,
            "verified_records": sum(len(s.records) for s in snapshots),
        }
        return snapshots, tokens, next_eid, telemetry

    @staticmethod
    def _summarize_verified_finding(claim: str, records: Sequence[EvidenceRecord]) -> str:
        if not records:
            return ""
        sup = [r for r in records if r.stance == "supports"]
        con = [r for r in records if r.stance == "contradicts"]
        ctx = [r for r in records if r.stance == "context"]
        if sup and con:
            return f"Evidence is mixed: {sup[0].publisher} supports the claim while {con[0].publisher} highlights counter-evidence or limitations."
        if con:
            return f"Public sources ({', '.join(r.publisher for r in con[:2])}) undercut or complicate this claim."
        if sup:
            return f"Public sources ({', '.join(r.publisher for r in sup[:2])}) corroborate this claim."
        if ctx:
            return f"Public sources ({', '.join(r.publisher for r in ctx[:2])}) provide relevant empirical context."
        return ""

    def run_and_verify_queries(
        self,
        claim_queries: Sequence[ClaimQuery],
        *,
        assignment: Any,
        public_brief: str,
        prefix: str = "",
        max_tokens: int = 1024,
        snapshot_id: str = "v1",
        phase: str = "upfront",
        total_budget: int = 16,
        per_question_base: int = 4,
        per_question_max: int = 6,
        start_index: int = 1,
        seen_urls: set[str] | None = None,
        seen_passages: list[str] | None = None,
        candidates: Sequence[Any] = (),
        current_year: int | None = None,
        stop_event: Any = None,
        on_activity: Callable[..., None] | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> tuple[list[EvidenceSnapshot], int, int, dict[str, Any]]:
        if not claim_queries or total_budget <= 0:
            return [], 0, start_index, {}

        seen_url_set = seen_urls if seen_urls is not None else set()
        seen_passage_list = seen_passages if seen_passages is not None else []
        confidential_text = assignment.confidential_context if assignment else ""
        allowed_years = _extract_brief_years(public_brief) if public_brief else set()
        origins = [self._match_claim_origin(cq, candidates) for cq in claim_queries]
        if phase == "followup":
            for cq, origin in zip(claim_queries, origins):
                if cq.writer_question_ids:
                    origin["writer_question_ids"] = list(cq.writer_question_ids)

        is_web = isinstance(self.fetcher, PublicWebFetcher)
        if on_progress:
            label = "upfront discovery questions" if phase == "upfront" else "material claims"
            on_progress(f"Searching {len(claim_queries)} {label} in parallel against public web sources")

        # When Gemini or Local Judge is selected on live web research, use the streamlined
        # Link-Check + Local-Strip + Parallel Per-Page Extract-and-Decide pipeline!
        if is_web and self.llm.supports_parallel:
            return self._run_parallel_llm_pipeline(
                claim_queries,
                snapshot_id=snapshot_id,
                phase=phase,
                confidential_text=confidential_text,
                public_text=public_brief,
                total_budget=total_budget,
                per_question_base=per_question_base,
                per_question_max=per_question_max,
                start_index=start_index,
                seen_urls=seen_url_set,
                seen_passages=seen_passage_list,
                origins=origins,
                current_year=current_year,
                allowed_years=allowed_years,
                stop_event=stop_event,
                on_activity=on_activity,
                on_progress=on_progress,
            )

        # Local writer-model pipeline (Gate 1-3 deterministic funnel + Gate 4 fail-closed batched verifier).
        phase_deadline = time.monotonic() + self.phase_deadline_s
        tokens = 0
        single_claim = len(claim_queries) == 1
        if on_activity and single_claim:
            on_activity(
                stage="claim",
                claim=claim_queries[0].claim,
                question=claim_queries[0].falsification,
                **origins[0],
            )

        fetched_cache: dict[str, dict[str, Any]] = {}
        telemetry: dict[str, Any] = {"research_llm": self.llm.mode}
        raw_snapshots, overflow_urls = run_research_batch(
            claim_queries,
            self.fetcher,
            snapshot_id=snapshot_id,
            phase=phase,
            confidential_text=confidential_text,
            public_text=public_brief,
            total_budget=total_budget,
            per_question_base=per_question_base,
            per_question_max=per_question_max,
            start_index=start_index,
            seen_urls=seen_url_set,
            seen_passages=seen_passage_list,
            fetched_cache=fetched_cache,
            on_activity=on_activity,
            stop_event=stop_event,
            max_workers=self.max_workers,
            telemetry_out=telemetry,
        )

        next_eid = start_index + sum(len(snap.records) for snap in raw_snapshots)
        verified_snapshots: list[EvidenceSnapshot] = []
        assessments: list[dict[str, Any] | None] = []

        for q_idx, (cq, snap) in enumerate(zip(claim_queries, raw_snapshots)):
            if stop_event is not None and stop_event.is_set():
                raise RunCancelled("Run stopped.")
            if on_progress:
                on_progress(f"Verifying sources for question {q_idx + 1} of {len(raw_snapshots)}")

            needs_verification = bool(snap.records) and (
                any(rec.stance == "unresolved" for rec in snap.records) or on_activity is not None
            )
            assessment = None
            if needs_verification:
                snap, assessment, used = self._verify_snapshot_batched(
                    snap, prefix=prefix, max_tokens=max_tokens, stop_event=stop_event
                )
                tokens += used
            verified_snapshots.append(snap)
            assessments.append(assessment)
            if is_web and snap.queries and not snap.has_verified_evidence and hasattr(self.fetcher, "invalidate_search_cache"):
                self.fetcher.invalidate_search_cache(snap.queries)

        kept_so_far = sum(len(s.records) for s in verified_snapshots)
        remaining_budget = max(0, total_budget - kept_so_far)
        if remaining_budget > 0 and is_web and time.monotonic() < phase_deadline:
            ref_toks: list[int] = []
            # Only use LLM query reformulation on real backends (avoids shifting finite unit-test Mock side_effects).
            ref_llm = self.llm if getattr(self.llm, "allow_repair_retry", False) else None
            additions = expand_research_snapshots(
                verified_snapshots,
                overflow_urls,
                self.fetcher,
                remaining_budget=remaining_budget,
                per_question_max=per_question_max,
                start_index=next_eid,
                seen_urls=seen_url_set,
                seen_passages=seen_passage_list,
                fetched_cache=fetched_cache,
                stop_event=stop_event,
                max_workers=self.max_workers,
                confidential_text=confidential_text,
                public_text=public_brief,
                reformulate_llm=ref_llm,
                current_year=current_year,
                allowed_years=allowed_years,
                tokens_out=ref_toks,
                claim_queries=claim_queries,
                on_activity=on_activity,
            )
            tokens += sum(ref_toks)
            for q_idx, extra_recs in additions.items():
                next_eid += len(extra_recs)
                snap = verified_snapshots[q_idx]
                merged_records = list(snap.records) + list(extra_recs)
                merged_snap = replace(snap, records=merged_records)
                updated_snap, extra_assess, used = self._verify_snapshot_batched(
                    merged_snap, prefix=prefix, max_tokens=max_tokens, stop_event=stop_event
                )
                tokens += used
                if extra_assess is not None:
                    verified_snapshots[q_idx] = updated_snap
                    assessments[q_idx] = extra_assess

        if on_activity:
            is_recorded = not is_web
            for q_idx, (cq, snap, assessment) in enumerate(zip(claim_queries, verified_snapshots, assessments)):
                if not single_claim:
                    on_activity(stage="claim", claim=cq.claim, question=cq.falsification, **origins[q_idx])
                for rec in snap.records:
                    on_activity(stage="passage", recorded=is_recorded, record=asdict(rec))
                if snap.has_verified_evidence:
                    outcome = "Passages verified for drafting." if phase == "upfront" else "Passages verified for revision."
                elif snap.records:
                    outcome = "Sources reviewed; none directly established the claim."
                else:
                    outcome = "No usable public passage found."
                on_activity(stage="finding", outcome=outcome, gaps=snap.gaps, **(assessment or {}))

        telemetry["verified_records"] = sum(
            1 for s in verified_snapshots for r in s.records if r.stance in _VERIFIED_STANCES
        )
        return verified_snapshots, tokens, next_eid, telemetry

    def run_upfront(
        self,
        assignment: Any,
        problem_text: str,
        *,
        prefix: str = "",
        max_tokens: int = 1024,
        context_limit_tokens: int | None = None,
        snapshot_idx: int = 1,
        seen_urls: set[str],
        seen_passages: list[str],
        start_index: int = 1,
        stop_event: Any = None,
        on_activity: Callable[..., None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        now: datetime | None = None,
    ) -> ResearchPhaseResult:
        cur_year = (now if now is not None else datetime.now().astimezone()).year
        public_brief = (
            assignment.render_public(now=now)
            if assignment
            else f"{writing.current_date_context(now)}\n{problem_text}"
        )
        local_prefix = prefix if self.llm.mode == "local" else ""
        prompt = f"{local_prefix}{public_brief}\n\n{PLAN_RESEARCH_REQUEST}"
        raw_plan, tokens, limited = self.llm.generate_text(
            prompt, max_tokens=min(max_tokens, 768), stop_event=stop_event
        )
        need, questions = parse_research_plan(
            raw_plan, max_questions=5, current_year=cur_year, brief_text=public_brief
        )
        # If truncated and nothing salvaged, try 1 concise repair retry on real backends.
        if (limited and not questions) and getattr(self.llm, "allow_repair_retry", False):
            repair_prompt = (
                f"{prompt}\n\nKeep JSON very compact (max 3 short questions) so it does not truncate."
            )
            raw_plan2, toks2, _lim2 = self.llm.generate_text(
                repair_prompt, max_tokens=min(max_tokens, 768), stop_event=stop_event
            )
            tokens += toks2
            need, questions = parse_research_plan(
                raw_plan2, max_questions=5, current_year=cur_year, brief_text=public_brief
            )
        elif limited and not questions:
            need, questions = "none", []

        budget = compute_research_budget(
            assignment.target_words if assignment else None,
            len(assignment.context) if assignment else 0,
            need=need,
            context_limit_tokens=context_limit_tokens,
        )
        if need == "none" or not questions or budget.upfront_records <= 0:
            if on_activity:
                on_activity(stage="finding", outcome="No upfront public web research needed for this brief.", gaps=[])
            return ResearchPhaseResult([], budget, tokens, start_index, False, {"research_llm": self.llm.mode})

        questions = questions[: budget.max_upfront_questions]
        snapshots, used_toks, next_eid, telemetry = self.run_and_verify_queries(
            questions,
            assignment=assignment,
            public_brief=public_brief,
            prefix=prefix,
            max_tokens=max_tokens,
            snapshot_id=f"v{snapshot_idx}",
            phase="upfront",
            total_budget=budget.upfront_records,
            per_question_base=budget.per_question_base,
            per_question_max=budget.per_question_max,
            start_index=start_index,
            seen_urls=seen_urls,
            seen_passages=seen_passages,
            current_year=cur_year,
            stop_event=stop_event,
            on_activity=on_activity,
            on_progress=on_progress,
        )
        material = bool(snapshots and any(s.records or s.finding for s in snapshots))
        return ResearchPhaseResult(snapshots, budget, tokens + used_toks, next_eid, material, telemetry)

    def run_followup(
        self,
        assignment: Any,
        problem_text: str,
        candidates: Sequence[Any],
        *,
        prefix: str = "",
        max_tokens: int = 1024,
        snapshot_idx: int = 1,
        max_claims: int = DEFAULT_MAX_CLAIMS,
        max_total_records: int = DEFAULT_MAX_TOTAL_RECORDS,
        existing_snapshots: list[EvidenceSnapshot] | None = None,
        round_digest: Any | None = None,
        seen_urls: set[str] | None = None,
        seen_passages: list[str] | None = None,
        start_index: int = 1,
        per_question_base: int = 4,
        per_question_max: int = 6,
        stop_event: Any = None,
        on_activity: Callable[..., None] | None = None,
        on_progress: Callable[[str], None] | None = None,
        now: datetime | None = None,
    ) -> tuple[list[EvidenceSnapshot], int, int, dict[str, Any]]:
        if not candidates or max_total_records <= 0:
            return [], 0, start_index, {}

        public_brief = (
            assignment.render_public(now=now)
            if assignment
            else f"{writing.current_date_context(now)}\n{problem_text}"
        )
        confidential_text = assignment.confidential_context if assignment else ""
        # Redact confidential figures/codenames from Round 1+ drafts before the follow-up planner reads them.
        top_drafts = "\n\n".join(
            f"Draft {c.id + 1}:\n{redact_confidential_draft(c.text, confidential_text, public_brief)}"
            for c in candidates[:2]
        )

        local_prefix = prefix if self.llm.mode == "local" else ""
        prompt_parts = [f"{local_prefix}{public_brief}"]
        has_existing_evidence = bool(
            existing_snapshots and any(s.records or s.finding for s in existing_snapshots)
        )
        if existing_snapshots:
            prompt_parts.append(summarize_dossier_for_planner(existing_snapshots))
        prompt_parts.append(top_drafts)
        if round_digest and round_digest.has_feedback():
            review_notes = []
            for a_id, b_id, rab, rba in round_digest.split_tradeoffs[:2]:
                review_notes.append(f"Split between Draft {a_id + 1} and Draft {b_id + 1}: {rab} / {rba}")
            for cand in candidates[:2]:
                fb = round_digest.by_draft.get(cand.id)
                if fb and fb.weaknesses:
                    review_notes.append(f"Critique on Draft {cand.id + 1}: {'; '.join(fb.weaknesses)}")
            if review_notes:
                prompt_parts.append("Round review signals:\n" + "\n".join(f"- {n}" for n in review_notes))

        latest_round = max((getattr(c, "round", 1) for c in candidates), default=0)
        writer_questions: list[str] = []
        seen_wq: set[str] = set()
        writer_ids: set[str] = set()
        for cand in candidates:
            reqs = getattr(cand, "research_requests", None) or []
            if getattr(cand, "round", 1) != latest_round or not reqs:
                continue
            for number, q in enumerate(reqs, start=1):
                clean_q = redact_confidential_draft(q, confidential_text, public_brief)
                key = " ".join(clean_q.split()).lower()
                if not key or key in seen_wq:
                    continue
                seen_wq.add(key)
                strat = getattr(cand, "strategy", "draft")
                ref = f"D{cand.id + 1}Q{number}"
                writer_ids.add(ref)
                writer_questions.append(f"[{ref}] Draft {cand.id + 1} ({strat}): {clean_q}")
                if len(writer_questions) >= 12:
                    break
            if len(writer_questions) >= 12:
                break
        if writer_questions:
            prompt_parts.append(
                f"Writer-raised research questions from Round {latest_round} drafts "
                "(advisory leads — triage alongside the drafts, dossier, and review signals):\n"
                + "\n".join(f"- {q}" for q in writer_questions)
            )

        cur_year = (now if now is not None else datetime.now().astimezone()).year
        if existing_snapshots:
            prompt_parts.append(FOLLOWUP_RESEARCH_REQUEST.format(max_questions=max_claims))
        else:
            prompt_parts.append(CLAIM_REQUEST)
        if writer_ids:
            prompt_parts.append(
                'For each claim add "writer_question_ids": an array of the supplied IDs that prompted this claim. Use [] for an independent claim.'
            )
        prompt = "\n\n".join(prompt_parts)

        raw_query, tokens, limited = self.llm.generate_text(
            prompt, max_tokens=min(max_tokens, 768), stop_event=stop_event
        )
        claim_queries, explicit_empty = parse_claim_queries_detailed(
            raw_query, max_claims=max_claims, current_year=cur_year, brief_text=public_brief
        )
        if not claim_queries and not explicit_empty and getattr(self.llm, "allow_repair_retry", False):
            repair_prompt = f"{prompt}\n\nPrevious response was invalid JSON. Return ONLY a raw JSON array (or [])."
            raw_query2, toks2, limited2 = self.llm.generate_text(
                repair_prompt, max_tokens=min(max_tokens, 768), stop_event=stop_event
            )
            tokens += toks2
            limited = limited2
            raw_query = raw_query2
            claim_queries, explicit_empty = parse_claim_queries_detailed(
                raw_query2, max_claims=max_claims, current_year=cur_year, brief_text=public_brief
            )
        if limited and not claim_queries:
            explicit_empty = False

        claim_queries = [
            replace(cq, writer_question_ids=tuple(ref for ref in cq.writer_question_ids if ref in writer_ids))
            for cq in claim_queries
        ]
        if claim_queries and existing_snapshots:
            prior_claims = [
                snap.claim
                for snap in existing_snapshots
                if snap.claim and not getattr(snap, "is_one_sided", False)
            ]
            filtered_queries = [cq for cq in claim_queries if not is_duplicate_claim(cq.claim, prior_claims)]
            if not filtered_queries:
                claim_queries = []
                explicit_empty = True
            else:
                claim_queries = filtered_queries

        if not claim_queries:
            if not explicit_empty:
                reason = "truncated at token limit" if limited else "invalid or unusable response"
                preview = sanitize_passage(raw_query, max_chars=600)
                print(
                    f"[conclave.research] follow-up claim parse failed ({reason}): {preview!r}",
                    file=sys.stderr,
                    flush=True,
                )
            if on_activity:
                if explicit_empty:
                    if has_existing_evidence:
                        message = "Existing research dossier covers the drafts; no follow-up search needed."
                    elif existing_snapshots:
                        message = (
                            "No usable public sources were retrieved earlier and no new follow-up claim "
                            "was searched; continuing without external evidence."
                        )
                    else:
                        message = "No public claim selected."
                    on_activity(stage="finding", outcome=message, gaps=[])
                else:
                    reason = "truncated at token limit" if limited else "invalid or unusable response"
                    preview = sanitize_passage(raw_query, max_chars=600)
                    message = (
                        "The researcher output hit its token limit before returning a claim."
                        if limited
                        else "The researcher returned no usable claim to check."
                    )
                    extra: dict[str, Any] = {"parse_error": reason}
                    if preview:
                        extra["raw_preview"] = preview
                    on_activity(stage="finding", outcome=message, gaps=[], **extra)
            return [], tokens, start_index, {"research_llm": self.llm.mode}

        snapshots, used_toks, next_eid, telemetry = self.run_and_verify_queries(
            claim_queries,
            assignment=assignment,
            public_brief=public_brief,
            prefix=prefix,
            max_tokens=max_tokens,
            snapshot_id=f"v{snapshot_idx}",
            phase="followup",
            total_budget=max_total_records,
            per_question_base=per_question_base,
            per_question_max=per_question_max,
            start_index=start_index,
            seen_urls=seen_urls,
            seen_passages=seen_passages,
            candidates=candidates,
            current_year=cur_year,
            stop_event=stop_event,
            on_activity=on_activity,
            on_progress=on_progress,
        )
        return snapshots, tokens + used_toks, next_eid, telemetry


def make_default_fetcher(cache_dir: str | Path = ".swarm-cache") -> PublicWebFetcher:
    cache_root = Path(cache_dir or ".swarm-cache")
    return PublicWebFetcher(cache_path=cache_root / "research_cache.sqlite")
