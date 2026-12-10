# Conclave Research Agent — Architecture & Design

**Status:** Implemented (`swarm_reason/research/`)  
**Related Docs:** [Conclave Architecture & Research Foundations](conclave-design.md) · [README](../README.md)

---

## 1. Design Philosophy

Conclave's public web research agent has one job: **put high-signal, verified, balanced public evidence into the shared writer/reviewer KV prefix — fast, safely, and without noise.**

The subsystem is intentionally **lean and SearXNG-native**:
- **SearXNG is the single search backend.** SearXNG already aggregates upstream engines (Brave, Bing, Google, DuckDuckGo, arXiv, Wikipedia, etc.) and exposes structured JSON metadata (`?format=json`: titles, snippets, dates, multi-engine consensus, and `unresponsive_engines`). Conclave exploits that metadata directly rather than wrapping a second metasearch layer around it.
- **Noise prevention is the primary architectural invariant.** Every stage acts as a strict filter in a **4-Gate Anti-Noise Funnel**, failing closed rather than leaking unverified or off-topic text into writer prompts.
- **Privacy and network safety are enforced by construction.** Confidential brief notes are fingerprinted, scrubbed from drafts prior to follow-up planning, and blocked at a single mandatory query egress choke point; all non-SearXNG HTTP fetches and redirects are validated against private/loopback IP ranges.
- **Small, stdlib-first footprint.** Core retrieval, HTML extraction, SSRF checks, and caching rely strictly on Python's standard library (`sqlite3`, `urllib`, `html.parser`, `ipaddress`), paired with a bounded 2-wave loop.

---

## 2. Noise, Reliability & Security Invariants

Each stage of `swarm_reason/research/` targets a specific failure mode common in web-augmented writing systems:

| Failure Mode | Architectural Safeguard |
|---|---|
| **SEO spam, forums & off-topic homonyms** | **Gate 1 (Pre-Fetch SERP Triage):** Uses SearXNG `?format=json` (with title+snippet HTML fallback), drops junk hosts/paths, requires title+snippet content overlap, ranks by multi-engine consensus + host authority, and caps 1 URL per domain per question. |
| **Off-topic / paywall-stub passages & dropped tables** | **Gate 2 (Content-Root + Hard Relevance Floor):** Isolates `<article>`/`<main>`, prunes boilerplate/cookie/paywall chrome, preserves compact HTML tables and short domain tokens (`AI`, `EU`, `SR 11-7`, `19%`), and **rejects any page below a minimum overlap floor**. |
| **Truncated verification leaking unverified text** | **Gate 4 (Fail-Closed Verification):** Scales verification `max_tokens` with record count (`220 + 95 * N`), allows 1 concise JSON repair retry, and **fails closed** — never injecting unverified passages into the writer dossier. |
| **Vague filler records wasting KV budget** | **Strict 4-Way Classification:** Only `supports`, `contradicts`, and concrete `context` enter `snap.records`; vague/off-topic pages are dropped with a concise 1-line `gap` note. |
| **Syndicated reprints & secondary paraphrases** | **Gate 3 (Authority & Clustering):** 3-tier host authority, per-domain cap, canonical URL normalization (tracking params stripped), 3-gram syndication dedup, and secondary-paraphrase clustering. |
| **One-sided evidence or zero-yield queries** | **Targeted Wave 2 Refinement:** Side-aware overflow pulling for `ONE_SIDED` snapshots, `pageno=2` pagination on the missing side, and 1-shot LLM query reformulation (with cache eviction) on `ALL_NOISE`. |
| **Misattributed or uncaveated citations** | **Limitations & Attribution Audit:** Verifier populates `EvidenceRecord.limitations` (sample size, sponsor, scope); a post-draft citation audit catches fabricated IDs, stance inversions, and ungrounded figures. |
| **Confidential data leaks & SSRF** | **Privacy & Network Boundary:** `ConfidentialityGuard` enforces a single egress check on every outbound query; `DraftRedactor` scrubs confidential spans from Round 1+ drafts before planning; `DocumentFetcher` blocks loopback/RFC1918/link-local IPs across all redirects. |
| **Cache contention & backend coupling** | **SQLite WAL + `ResearchLLM` Protocol:** Concurrent O(1) SQLite WAL upserts with negative TTLs and host cooldowns; decoupled LLM routing across Gemini, local CoT judge, and the local writer model. |

---

## 3. Package Architecture

### 3.1 Module Layout

```text
swarm_reason/research/
├── __init__.py   # Public package exports
├── types.py      # Immutable dataclasses: ClaimQuery, SearchHit, EvidenceRecord, EvidenceSnapshot, ResearchBudget
├── searxng.py    # SearXNG client (JSON-first + HTML fallback, pacing, health), SSRF-safe DocumentFetcher,
│                 # SQLite WAL ResearchCache, and deterministic ReplayFetcher
├── extract.py    # Gates 1–3: SERP triage, content-root/table/arXiv extractor with hard relevance floor,
│                 # 3-tier authority scoring, and syndication/paraphrase clustering
├── verify.py     # ConfidentialityGuard + DraftRedactor, ResearchLLM adapters (Gemini / Judge / Local),
│                 # XML prompt-injection fencing, Gate 4 fail-closed verifier, and citation attribution audit
├── agent.py      # ResearchAgent (upfront + follow-up bounded 2-wave loop) & KV-budgeted dossier renderer
└── activity.py   # Structured research activity event helpers for Swarm Room telemetry
```

### 3.2 End-to-End 4-Gate Anti-Noise Funnel

```mermaid
flowchart TB
    SOLVER["Solver (solver.py): brief, drafts, review digest, writer questions"] --> AGENT["ResearchAgent (agent.py)"]

    subgraph Planning["1. Plan & Privacy Boundary (verify.py)"]
        REDACT["DraftRedactor (scrubs confidential spans from R1+ drafts)"]
        PLAN["ResearchLLM Planner (schema + 1 repair retry)"]
        GUARD["ConfidentialityGuard (single mandatory egress gate)"]
        REDACT --> PLAN --> GUARD
    end

    AGENT --> Planning
    GUARD -->|"Validated public queries"| SEARX["SearXNG Client (searxng.py): ?format=json (HTML fallback), paced batches"]

    subgraph Funnel["2. Four-Gate Anti-Noise Funnel"]
        G1["Gate 1: Pre-Fetch SERP Triage (extract.py) — drop junk hosts/paths, require title+snippet match, rank by engine consensus + authority, cap 1/domain"]
        FETCH["SSRF-Safe DocumentFetcher (searxng.py) — blocks loopback/LAN, gzip/charset, arXiv /html/, domain cooldowns"]
        G2["Gate 2: Extraction & Relevance Floor (extract.py) — article/main root, strip chrome/paywalls, tables + short tokens, hard min-overlap floor"]
        G3["Gate 3: Dedup & Independence (extract.py) — canonical URL, 3-gram syndication, secondary paraphrase cluster"]
        G4["Gate 4: Fail-Closed Verifier (verify.py) — XML fencing, scaled max_tokens + 1 repair, keep ONLY supports/contradicts/context + limitations"]

        G1 --> FETCH --> G2 --> G3 --> G4
    end

    SEARX --> G1
    SEARX <--> CACHE[("SQLite WAL Cache (.swarm-cache/research_cache.sqlite): searches 6h, pages 24h, failures 15m")]
    FETCH <--> CACHE

    G4 --> ASSESS{"Coverage Check (max 1 Wave-2 refinement)"}
    ASSESS -->|"ONE_SIDED / UNDER_EVIDENCED / CONFLICTED"| G1
    ASSESS -->|"ALL_NOISE (0 verified)"| REFORM["1-shot LLM Query Reformulation"] --> GUARD
    ASSESS -->|"SUFFICIENT or budget/deadline hit"| DOSSIER["KV-Budgeted Dossier (agent.py): Immutable Snapshot vN"] --> SOLVER
```

---

## 4. Component Details

### 4.1 SearXNG Client, Fetcher & SQLite Cache (`searxng.py`)

#### SearXNG-First Search (`SearxngClient`)
- **JSON-first with seamless HTML fallback:** Requests `<base>/search?q=...&format=json` (plus `pageno=2` in Wave 2, and optional `categories=science` for paper/benchmark queries). Structured JSON returns `{url, title, content, publishedDate, engines, score, unresponsive_engines}`. If an instance disables JSON (HTTP 400/403), the client disables JSON for the session and falls back to an HTML parser that extracts `url`, `title`, `snippet`, `date`, and error banners.
- **Multi-engine consensus signal:** Tracks `len(engines)` — how many upstream engines returned the same URL — as a strong, zero-cost filter against single-engine SEO spam.
- **Pacing & Degraded-Response Guard:** Paces batches (`search_batch_size=2`, `search_pause_s=1.5s`) to avoid tripping upstream rate limits. Responses with suspended/CAPTCHA/rate-limited engines are flagged degraded and excluded from cache writes.
- **Single Egress Choke Point:** Every outbound query passes `ConfidentialityGuard.check(query)` before leaving the host.

#### SSRF-Safe `DocumentFetcher`
- **Network Safety:** Permits only `http`/`https`. Resolves DNS via `socket.getaddrinfo` before connecting and rejects loopback (`127.0.0.0/8`, `::1`), RFC1918 private networks (`10/8`, `172.16/12`, `192.168/16`), link-local/metadata (`169.254/16`, `fe80::/10`), and multicast — re-verified on every redirect (`max_redirects=4`). Only `SearxngClient` may contact the user-configured `CONCLAVE_SEARXNG_URL`.
- **Canonical URLs & HTTP Hygiene:** Lowercases hostnames, strips fragments and tracking parameters (`utm_*`, `fbclid`, `gclid`, `ref`), handles `gzip`/`deflate`, detects charset, and caps HTML reads at `512 KB`.
- **arXiv Fast-Path:** Rewrites `arxiv.org/pdf/<id>(.pdf)` → `arxiv.org/html/<id>` (falling back to `arxiv.org/abs/<id>`) so primary technical papers are read cleanly without external PDF dependencies; uses `pdftotext`/`pypdf` when installed for `.gov`/`.edu` PDFs.
- **Typed Fetch Outcomes & Per-Domain Cooldowns:** Distinguishes `ok | cached | blocked | paywall | timeout | unsupported | ssrf_blocked | empty` and places repeatedly failing hosts into temporary cooldown (`domain_health`) so later waves do not waste time on WAF-blocked domains.

#### SQLite WAL Cache (`ResearchCache`)
Stored at `.swarm-cache/research_cache.sqlite` using stdlib `sqlite3` in WAL mode:
- `search_cache`: 6-hour TTL for clean non-empty SERP results (evictable on `ALL_NOISE`).
- `page_cache`: 24-hour TTL for `ok` pages, 15-minute negative cache for `blocked`/`paywall`/`empty`, 3-minute negative cache for `timeout`, versioned by `EXTRACTOR_VERSION`.
- `domain_health`: Persists host cooldowns across rounds and runs.

---

### 4.2 Deterministic Noise Funnel (`extract.py`)

Eliminates the majority of low-signal web results before the LLM verifier spends a token.

#### Gate 1 — Pre-Fetch SERP Triage
1. **Hard Blocklist:** Drops dictionaries/glossaries, low-signal social/UGC threads (`reddit.com`, `quora.com`, `pinterest.com`, `youtube.com`, `tiktok.com`, `x.com`, etc.), non-article paths (`/tag/`, `/category/`, `/author/`, `/search`, `/webinar`, `/pricing`, `/login`), and hosts in cooldown.
2. **Title + Snippet Relevance Gate:** Drops hits with zero content-term overlap against `(claim + query)` when SERP metadata is present.
3. **3-Tier Host Authority & Ranking:**
   - **Tier 1 (Primary):** `.gov`, `.edu`, `.mil`, `arxiv.org`, `sec.gov`, `federalreserve.gov`, `bis.org`, `oecd.org`, `nature.com`, `science.org`, `acm.org`, `ieee.org`, and official docs/research blogs of named entities in the claim.
   - **Tier 2 (Institutional / Reputable):** Research institutes, standards bodies, established technical and financial reporting.
   - **Tier 3 (General Web):** Remaining non-blocked hosts.
   - Ranks hits by `authority_bonus + 0.5 * min(len(engines), 3) + serp_relevance + recency_bonus`.
4. **Per-Domain Diversity Cap:** At most 1 URL per host per question in Wave 1.

#### Gate 2 — Content-Root Extraction & Hard Relevance Floor
1. **DOM Pruning & Content Root:** Strips navigation/footer/aside/script/style tags and boilerplate containers (`cookie|consent|newsletter|sidebar|related|comment|promo|paywall|breadcrumb|share|social`), prefers `<article>` / `<main>` / `role="main"` when substantial, and flags paywall stubs.
2. **Multi-Unit Extraction:** Extracts prose sentences (preserving antecedents), compact HTML tables (`<= 12` rows, `<= 6` columns), and substantive bulleted findings with section leads.
3. **Entity & Short-Token Scorer + Hard Floor:** Preserves short uppercase acronyms (`AI`, `US`, `EU`, `Q1`–`Q4`), alphanumeric identifiers (`SR 11-7`, `GPT-5`, `SWE-bench`), and numbers/percentages. Requires at least 2 distinct matched content terms (or 1 rare entity/alphanumeric code) — otherwise rejects the page cleanly.
4. **High-Authority Snippet Fallback:** Only if *all* fetched Tier 1/2 pages are blocked/paywalled, permits at most one Gate-1-passing SERP snippet explicitly caveated with `limitations="Search snippet only; full page blocked by host"`.

#### Gate 3 — Deduplication & Independence Clustering
- Canonical URL deduplication across the full run.
- Syndication deduplication via 3-gram overlap (`>= 0.50`).
- Secondary paraphrase clustering: drops redundant Tier 3 pages sharing distinctive figures and named entities with a higher-authority or fresher source.

---

### 4.3 Privacy Firewall, Verifier & Citation Audit (`verify.py`)

#### Privacy Firewall (`ConfidentialityGuard` + `DraftRedactor`)
- Builds a `ConfidentialFingerprint` once per run from `confidential_context` minus `render_public()` (capturing figures with currency/percent units, proprietary acronyms, codenames, emails/domains, and distinctive phrases).
- `DraftRedactor` replaces matching spans with `[INTERNAL_REDACTED]` in Round 1+ drafts before the follow-up planner sees them.
- `ConfidentialityGuard.check(query)` enforces a mandatory egress gate inside `SearxngClient.search()`.

#### Decoupled `ResearchLLM` Adapters
Selectable via `--research-llm auto|gemini|local|judge` (or the **Research model** selector in Studio):
- **`GeminiResearchLLM` (`research_llm="gemini"`):** Native `responseSchema` + `ThreadPoolExecutor` parallelism for batched SERP link selection (`select_links_with_llm`) and parallel per-page extract-and-verify (`extract_and_verify_page_with_llm`) backed by deterministic verbatim quote grounding (`ground_quote_in_text`). Receives only public context and redacted drafts.
- **`LocalJudgeResearchLLM` (`research_llm="judge"`):** Runs the same link-check + parallel extract-and-verify pipeline against the local `llama-server` CoT judge (`CONCLAVE_LOCAL_JUDGE_URL`) with 100% local privacy.
- **`SolverResearchLLM` (`research_llm="local"`):** Uses Conclave's local writer model (`Solver.answer`) at `temperature=0.0` with Gates 1–3 deterministic triage/extraction, Gate 4 record-scaled fail-closed verification, and 1 JSON repair retry.

#### Gate 4 — Fail-Closed Verification & Prompt-Injection Fencing
- Normalizes Unicode (stripping zero-width/bidi control characters), sanitizes control tokens, and wraps untrusted external text in explicit delimiters:
  ```xml
  <external_source id="E1" publisher="nature.com" date="2026-09-14" tier="primary" untrusted="true">
    <title>...</title>
    <passage>...</passage>
  </external_source>
  ```
- Scales `max_tokens = min(opts.max_tokens, max(450, 220 + 95 * len(records)))` so multi-record Wave-2 verifications do not truncate.
- Classifies each record strictly into `supports`, `contradicts`, `context`, or `drop`, populates `EvidenceRecord.limitations`, and fails closed (emitting a gap rather than unverified text) if verification still fails after 1 retry.

#### Post-Draft Citation Attribution Audit
- **Always-on deterministic audit (0 tokens):** Flags unknown/fabricated `[E#]` tags, affirmative citations relying solely on a `contradicts` record without hedging, and figures absent from the cited passage and brief context.
- **Optional semantic pass:** Classifies sentences containing `[E#]` tags as `SUPPORTED | OVERSTATED | MISATTRIBUTED | CONTRADICTED`, routing violations into revision feedback and Editorial Review.

---

### 4.4 Bounded 2-Wave `ResearchAgent` & Dossier Rendering (`agent.py`)

`ResearchAgent` exposes `run_upfront(...)`, `run_followup(...)`, and `audit_citations(...)`:

1. **Wave 1:** Plan → paced SearXNG search → Gate 1 SERP triage → parallel SSRF-safe fetch → Gate 2 extraction → Gate 3 dedup/clustering → Gate 4 fail-closed verification.
2. **Wave 2 (at most 1 refinement pass, bounded by budget and phase deadlines):**
   - `ONE_SIDED`: pulls from the missing side's overflow queue or queries SearXNG `pageno=2` on the missing side.
   - `ALL_NOISE`: evicts the unproductive SearXNG cache entry and runs 1 LLM query reformulation fed the rejected titles and drop reasons.
   - `UNDER_EVIDENCED` / `CONFLICTED`: draws top overflow or paginates the lighter side.
3. **Solver & UI Invariants:**
   - **KV-Cache Snapshot Consistency:** `Solver` rebuilds the shared evidence prefix only when `result.material_update` is `True`; empty follow-ups preserve `active_snapshot_id` so Round 1 pairwise comparisons stay valid.
   - **Monotonic IDs:** Evidence IDs (`E1, E2, …`) never collide across waves or dropped records.
   - **Two-Tier KV Packing:** Prioritizes `contradicts` → `supports` → `context` (breaking ties by authority tier and date), always rendering `limitations` on full-tier passages.

---

## 5. Offline Verification Suite

All research components are covered by deterministic offline unit tests with mocked SearXNG JSON/HTML responses and `ReplayFetcher` (no live network required):

- [`tests/test_research.py`](../tests/test_research.py) — SERP parsing, extraction, relevance floor, confidentiality leaks, citation checks, and dossier rendering.
- [`tests/test_research_agent.py`](../tests/test_research_agent.py) — 4-gate noise stress tests, fail-closed scaled verification, Wave-2 `ONE_SIDED` & `ALL_NOISE` recovery, SSRF redirect blocking, SQLite WAL caching, and `ResearchLLM` adapters.

Run them with:

```sh
.venv/bin/python -m unittest tests/test_research.py tests/test_research_agent.py -v
```
