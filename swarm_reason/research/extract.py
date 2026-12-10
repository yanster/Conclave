"""HTML stripping, deterministic anti-noise triage gates, passage extraction, and deduplication."""

from __future__ import annotations

from html.parser import HTMLParser
import re
from typing import Sequence
import unicodedata
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .types import EvidenceRecord, ResultDecision, SearchHit

_SKIP_EXTENSIONS = (".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".zip")

_LOW_SIGNAL_HOSTS = frozenset({
    # Dictionaries & glossaries
    "merriam-webster.com",
    "dictionary.cambridge.org",
    "vocabulary.com",
    "thesaurus.com",
    "dictionary.com",
    "collinsdictionary.com",
    "oxfordlearnersdictionaries.com",
    "wiktionary.org",
    # Social, UGC, forums & media-only hosts (high noise for factual verification)
    "reddit.com",
    "old.reddit.com",
    "quora.com",
    "pinterest.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "youtube.com",
    "youtu.be",
    "vimeo.com",
})

_PRIMARY_HOSTS = frozenset({
    "arxiv.org",
    "pubmed.ncbi.nlm.nih.gov",
    "pmc.ncbi.nlm.nih.gov",
    "nature.com",
    "science.org",
    "acm.org",
    "dl.acm.org",
    "ieee.org",
    "ieeexplore.ieee.org",
    "jmlr.org",
    "openreview.net",
    "aclanthology.org",
    "federalreserve.gov",
    "sec.gov",
    "bis.org",
    "oecd.org",
    "imf.org",
    "worldbank.org",
    "europa.eu",
    "eur-lex.europa.eu",
    "nist.gov",
    "who.int",
    "cdc.gov",
    "fda.gov",
    "bls.gov",
    "census.gov",
    "gao.gov",
    "cbo.gov",
    "metr.org",
    "deepmind.google",
    "openai.com",
    "anthropic.com",
    "ai.meta.com",
    "research.google",
    "microsoft.com",
    "github.com",
})

_INSTITUTIONAL_HOSTS = frozenset({
    "reuters.com",
    "apnews.com",
    "ft.com",
    "economist.com",
    "wsj.com",
    "bloomberg.com",
    "nytimes.com",
    "washingtonpost.com",
    "bbc.com",
    "bbc.co.uk",
    "theguardian.com",
    "arstechnica.com",
    "spectrum.ieee.org",
    "technologyreview.com",
    "brookings.edu",
    "rand.org",
    "nber.org",
    "pewresearch.org",
    "stanford.edu",
    "mit.edu",
    "berkeley.edu",
    "harvard.edu",
    "ox.ac.uk",
    "cam.ac.uk",
    "mckinsey.com",
    "bcg.com",
    "bain.com",
    "gartner.com",
    "forrester.com",
    "deloitte.com",
    "pwc.com",
    "kpmg.com",
    "ey.com",
})

_JUNK_PATH_RE = re.compile(
    r"(?:^|/)(?:tag|tags|category|categories|author|authors|topics?|search|events?|webinars?"
    r"|pricing|login|signin|sign-in|signup|sign-up|register|subscribe|account|cart|checkout)(?:/|$)",
    re.IGNORECASE,
)

_TRACKING_PARAM_PREFIXES = ("utm_", "mc_", "fbclid", "gclid", "msclkid", "yclid", "ref", "si")

_ARXIV_PDF_RE = re.compile(
    r"^https?://(?:www\.)?arxiv\.org/pdf/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z-]+/[0-9]{7})(?:\.pdf)?$",
    re.IGNORECASE,
)

_INJECTION_PATTERNS = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
    r"|override\s+(?:your\s+)?(?:system|safety|previous)\s+(?:prompt|instructions?|rules?)"
    r"|system\s+prompt|<\|im_start\|>|<\|im_end\|>|\[/?INST\]|\[/?SYSTEM_PROMPT\]"
    r"|</?think>|</?external_source[^>]*>)",
    re.IGNORECASE,
)

_SKIP_TAGS = frozenset({
    "script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "menu", "button",
})
_VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr",
})
_BLOCK_TAGS = frozenset({
    "p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "blockquote", "td", "th", "br", "tr",
})
_CONTENT_ROOT_TAGS = frozenset({"article", "main"})
_BOILERPLATE_ATTR_RE = re.compile(
    r"(?:^|[\s_-])(?:cookie|consent|gdpr|newsletter|subscribe|sidebar|related[-_]?posts?|recommended"
    r"|comments?|comment[-_]?list|promo|banner|paywall|breadcrumb|share[-_]?buttons?|social[-_]?links?"
    r"|menu|navbar|footer|site[-_]?header)(?:$|[\s_-])",
    re.IGNORECASE,
)
_BOILERPLATE_RE = re.compile(
    r"(?:skip to (?:main )?content|accept (?:all )?cookies?|cookie (?:policy|settings|preferences)"
    r"|subscribe to (?:continue|read)|sign in to (?:continue|read)|create a free account"
    r"|all rights reserved|enable javascript|privacy policy|terms of (?:use|service)"
    r"|please verify you are a human|access denied|403 forbidden)",
    re.IGNORECASE,
)
_PAYWALL_RE = re.compile(
    r"(?:subscribe to (?:continue|read|unlock)|already a subscriber|sign in to (?:continue|read)"
    r"|this (?:article|content) is (?:for|exclusive to) subscribers|start your free trial"
    r"|enable javascript and cookies to continue|verify you are human|checking your browser)",
    re.IGNORECASE,
)

_META_DATE_KEYS = frozenset({
    "article:published_time",
    "article:modified_time",
    "og:updated_time",
    "pubdate",
    "publishdate",
    "publish-date",
    "publish_date",
    "date",
    "dc.date",
    "dc.date.issued",
    "dcterms.issued",
    "dcterms.modified",
    "parsely-pub-date",
    "sailthru.date",
    "citation_publication_date",
    "citation_date",
})
_ISO_DATE_RE = re.compile(r"(?<!\d)((?:199\d|20\d{2}))(?:[-/.](\d{1,2})(?:[-/.](\d{1,2}))?)?(?!\d)")
_JSONLD_DATE_RE = re.compile(r'"date(?:Modified|Published)"\s*:\s*"([^"]{4,40})"', re.IGNORECASE)
_URL_DATE_RE = re.compile(r"/(20\d{2})/(0[1-9]|1[0-2])(?:/(0[1-9]|[12]\d|3[01]))?(?:/|$)")

_ANAPHORIC_START_RE = re.compile(
    r"^(?:as a result|therefore|thus|however|yet|still|consequently|in turn|moreover|furthermore|instead"
    r"|these\b|this\b|those\b|such\b|they\b|it\b|their\b|its\b)",
    re.IGNORECASE,
)

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "had",
    "can", "could", "would", "should", "into", "their", "they", "them", "than", "then", "when", "where",
    "which", "while", "such", "like", "been", "being", "more", "most", "very", "also", "only", "does",
    "not", "but", "about", "over", "under", "between", "through", "what", "how", "why", "who", "its",
    "our", "your", "out", "all", "any", "each", "some", "other", "new", "use", "used", "using", "many",
})

_METRIC_RE = re.compile(
    r"(?:\$\s?\d+(?:[.,]\d+)?\s?[bmkBMK]?|\b\d+(?:[.,]\d+)?\s?%|\b\d{1,3}(?:,\d{3})+\b|\b\d+(?:\.\d+)?x\b|\b\d{3,}\b)"
)


def _strip_invisible_unicode(text: str) -> str:
    """Normalize compatibility forms and drop zero-width/bidi format control characters."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in norm if unicodedata.category(ch) != "Cf")


def sanitize_passage(text: str, max_chars: int = 420) -> str:
    """Strip markup, invisible control chars, and prompt-injection strings from fetched web text."""
    clean = _strip_invisible_unicode(text or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    clean = _INJECTION_PATTERNS.sub("[redacted]", clean)
    if len(clean) > max_chars:
        clean = clean[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"
    return clean


def canonicalize_url(url: str) -> str:
    """Normalize a URL for deduplication and caching (strip fragments, tracking params, default ports)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if not host:
        return raw
    if host.startswith("www."):
        host = host[4:]
    port = parts.port
    netloc = host if (port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443)) else f"{host}:{port}"
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    kept_qs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if not any(k.lower() == p or k.lower().startswith(p) for p in _TRACKING_PARAM_PREFIXES)
    ]
    query = urlencode(sorted(kept_qs))
    return urlunsplit((scheme, netloc, path, query, ""))


def rewrite_arxiv_url(url: str) -> tuple[str, str] | None:
    """Map an arXiv PDF link to (html_url, abs_url) so primary papers can be read without a PDF parser."""
    m = _ARXIV_PDF_RE.match((url or "").strip())
    if not m:
        return None
    paper_id = m.group(1)
    return f"https://arxiv.org/html/{paper_id}", f"https://arxiv.org/abs/{paper_id}"


def _base_host(url: str) -> str:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host.removeprefix("www.")


def is_junk_url(url: str) -> tuple[bool, str]:
    """Check whether a URL should be dropped before fetching (blocklisted host, binary file, or junk path)."""
    raw = (url or "").strip()
    if not raw:
        return True, "drop_empty_url"
    try:
        parts = urlsplit(raw)
    except ValueError:
        return True, "drop_invalid_url"
    if parts.scheme.lower() not in ("http", "https"):
        return True, "drop_non_http"
    host = (parts.hostname or "").lower().removeprefix("www.")
    if not host:
        return True, "drop_invalid_url"
    if host in _LOW_SIGNAL_HOSTS or any(host.endswith("." + h) for h in _LOW_SIGNAL_HOSTS):
        return True, "drop_junk_host"
    if host == "linkedin.com" and "/posts/" in parts.path.lower():
        return True, "drop_junk_host"
    path_lower = parts.path.lower()
    if path_lower.endswith(_SKIP_EXTENSIONS):
        if rewrite_arxiv_url(raw) is not None:
            return False, ""
        return True, "drop_binary_extension"
    if _JUNK_PATH_RE.search(parts.path or ""):
        return True, "drop_junk_path"
    return False, ""


def host_authority_tier(url: str, claim: str = "") -> int:
    """Classify host authority: 1=primary/gov/edu/academic, 2=institutional/reputable, 3=general, 4=low-signal."""
    host = _base_host(url)
    if not host:
        return 4
    if host in _LOW_SIGNAL_HOSTS or any(host.endswith("." + h) for h in _LOW_SIGNAL_HOSTS):
        return 4
    if (
        host in _PRIMARY_HOSTS
        or any(host.endswith("." + h) for h in _PRIMARY_HOSTS)
        or host.endswith((".gov", ".gov.uk", ".gov.au", ".gov.ca", ".edu", ".ac.uk", ".mil", ".int"))
    ):
        return 1
    if host in _INSTITUTIONAL_HOSTS or any(host.endswith("." + h) for h in _INSTITUTIONAL_HOSTS):
        return 2
    # Official vendor/company domain explicitly named in the claim gets Tier 1.
    if claim:
        root_label = host.split(".")[0]
        if len(root_label) >= 4 and re.search(rf"\b{re.escape(root_label)}\b", claim, re.IGNORECASE):
            return 1
    return 3


def _date_sort_key(date_str: str) -> int:
    """Convert YYYY[-MM[-DD]] publication date to a sortable integer (0 if missing)."""
    m = re.match(r"^(\d{4})(?:-(\d{2})(?:-(\d{2}))?)?", (date_str or "").strip())
    if not m:
        return 0
    return int(m.group(1)) * 10000 + int(m.group(2) or 0) * 100 + int(m.group(3) or 0)


def _normalize_pub_date(raw: str) -> str:
    """Normalize an HTML/JSON-LD date string to YYYY-MM-DD, YYYY-MM, or YYYY."""
    m = _ISO_DATE_RE.search(raw or "")
    if not m:
        return ""
    year = int(m.group(1))
    if not (1990 <= year <= 2099):
        return ""
    if m.group(2):
        month = int(m.group(2))
        if not (1 <= month <= 12):
            return f"{year:04d}"
        if m.group(3):
            day = int(m.group(3))
            if 1 <= day <= 31:
                return f"{year:04d}-{month:02d}-{day:02d}"
        return f"{year:04d}-{month:02d}"
    return f"{year:04d}"


def _extract_tokens(text: str) -> set[str]:
    """Extract informative lexical tokens, preserving short domain acronyms (AI, EU, SR) and codes (11-7, 19%)."""
    if not text:
        return set()
    tokens: set[str] = set()
    # Preserve alphanumeric hyphen codes like 'sr 11-7', 'gpt-5', 'swe-bench'
    for code in re.findall(r"\b[A-Za-z0-9]+-[A-Za-z0-9]+\b", text):
        cl = code.lower()
        if len(cl) >= 3:
            tokens.add(cl)
    for raw in re.findall(r"\b[A-Za-z0-9]+%?\b", text):
        rl = raw.lower()
        if rl in _STOPWORDS:
            continue
        if len(rl) >= 3:
            tokens.add(rl)
        elif len(raw) == 2 and raw.isupper():
            # Keep 2-letter uppercase domain acronyms like AI, ML, EU, US, UK, SR, Q4
            tokens.add(rl)
        elif raw.endswith("%") and len(raw) >= 2:
            tokens.add(rl)
    return tokens


def _rare_entity_tokens(text: str) -> set[str]:
    """Identify capitalized entities, acronyms, and hyphenated codes that strongly anchor topic relevance."""
    if not text:
        return set()
    entities: set[str] = set()
    for code in re.findall(r"\b(?:[A-Z]{2,}[0-9-]*|[A-Za-z]+-[0-9]+[A-Za-z0-9-]*|[0-9]+-[0-9]+)\b", text):
        entities.add(code.lower())
    # Non-sentence-initial capitalized words (length >= 4)
    words = text.split()
    for idx, tok in enumerate(words):
        bare = tok.strip(".,;:!?\"'()[]{}")
        if idx > 0 and len(bare) >= 4 and bare[0].isupper() and bare.lower() not in _STOPWORDS:
            entities.add(bare.lower())
    return entities


def triage_serp_hits(
    hits: Sequence[SearchHit],
    claim: str,
    query: str,
    *,
    seen_urls: set[str] | None = None,
    domain_counts: dict[str, int] | None = None,
    cooldown_hosts: set[str] | None = None,
    max_per_domain: int = 1,
    fetch_limit: int = 4,
) -> list[tuple[SearchHit, ResultDecision]]:
    """Gate 1: Deterministic per-hit pre-fetch triage returning (hit, ResultDecision) ranked best-first."""
    seen = seen_urls or set()
    dom_counts = dict(domain_counts or {})
    cooldown = cooldown_hosts or set()
    target_tokens = _extract_tokens(f"{claim} {query}")
    query_tokens = _extract_tokens(query)
    entity_tokens = _rare_entity_tokens(f"{claim} {query}")

    scored_candidates: list[tuple[float, int, SearchHit, int]] = []
    dropped: list[tuple[SearchHit, ResultDecision]] = []
    local_seen_canon: set[str] = set()

    for idx, hit in enumerate(hits):
        canon = hit.canonical_url or canonicalize_url(hit.url)
        if not hit.url or hit.url in seen or (canon and (canon in seen or canon in local_seen_canon)):
            dropped.append((hit, ResultDecision("drop", "drop_duplicate_url", 0.0, 4)))
            continue
        junk, junk_reason = is_junk_url(hit.url)
        if junk:
            dropped.append((hit, ResultDecision("drop", junk_reason, 0.0, 4)))
            continue
        host = _base_host(hit.url)
        if host in cooldown:
            dropped.append((hit, ResultDecision("drop", "drop_host_cooldown", 0.0, 4)))
            continue
        tier = host_authority_tier(hit.url, claim)
        if tier >= 4:
            dropped.append((hit, ResultDecision("drop", "drop_low_authority", 0.0, tier)))
            continue

        serp_text = f"{hit.title} {hit.snippet}".strip()
        serp_rel = 0.0
        if serp_text and len(query_tokens) >= 2:
            hit_tokens = _extract_tokens(serp_text)
            overlap = len(hit_tokens & target_tokens)
            entity_hit = len(hit_tokens & entity_tokens)
            # Drop hits whose own SERP title + snippet show zero overlap with a substantive multi-word query.
            if overlap == 0 and entity_hit == 0 and len(serp_text) >= 40:
                dropped.append((hit, ResultDecision("drop", "drop_serp_mismatch", 0.0, tier)))
                continue
            serp_rel = min(3.0, overlap * 0.55 + entity_hit * 0.75)

        auth_bonus = {1: 2.2, 2: 1.3, 3: 0.5}.get(tier, 0.0)
        engine_bonus = 0.5 * min(len(hit.engines), 3)
        recency_bonus = 0.4 if _date_sort_key(hit.date) >= 20250000 else 0.0
        rank_bonus = max(0.0, 0.6 - idx * 0.06)
        total_score = round(auth_bonus + engine_bonus + serp_rel + recency_bonus + rank_bonus, 3)

        local_seen_canon.add(canon)
        scored_candidates.append((total_score, -idx, hit, tier))

    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

    results: list[tuple[SearchHit, ResultDecision]] = []
    fetch_count = 0
    for score, _neg_idx, hit, tier in scored_candidates:
        host = _base_host(hit.url)
        used = dom_counts.get(host, 0)
        if used >= max_per_domain:
            results.append((hit, ResultDecision("reserve", "reserve_domain_cap", score, tier)))
            continue
        if fetch_count < fetch_limit:
            dom_counts[host] = used + 1
            fetch_count += 1
            results.append((hit, ResultDecision("fetch", "fetch_ranked", score, tier)))
        else:
            results.append((hit, ResultDecision("reserve", "reserve_overflow", score, tier)))

    results.extend(dropped)
    return results


class _TextExtractor(HTMLParser):
    """Content-root HTML text, table, and metadata extractor that strips nav/chrome/boilerplate."""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._boilerplate_depth = 0
        self._root_stack: list[str] = []
        self._root_depth = 0
        self.chunks: list[str] = []
        self._root_chunks: list[str] = []
        self.title = ""
        self.in_title = False
        self.dates: list[str] = []
        # Compact table tracking
        self._in_table = False
        self._in_cell = False
        self._cur_cell: list[str] = []
        self._cur_row: list[str] = []
        self._cur_table: list[list[str]] = []
        self.tables: list[str] = []

    def _is_boilerplate_container(self, tag: str, attr_map: dict[str, str]) -> bool:
        if tag in _VOID_TAGS or tag in _CONTENT_ROOT_TAGS or tag in ("html", "body", "head", "title", "meta"):
            return False
        role = attr_map.get("role", "").lower()
        if role in ("navigation", "banner", "contentinfo", "complementary", "search", "dialog"):
            return True
        if attr_map.get("aria-hidden", "").lower() == "true":
            return True
        ident = f"{attr_map.get('id', '')} {attr_map.get('class', '')}".strip()
        return bool(ident and _BOILERPLATE_ATTR_RE.search(ident))

    def _emit_chunk(self, value: str) -> None:
        self.chunks.append(value)
        if self._root_depth > 0:
            self._root_chunks.append(value)

    def _emit_newline(self) -> None:
        if self.chunks and self.chunks[-1] != "\n":
            self.chunks.append("\n")
        if self._root_depth > 0 and self._root_chunks and self._root_chunks[-1] != "\n":
            self._root_chunks.append("\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        if tag == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or attr_map.get("itemprop") or "").lower()
            if key in _META_DATE_KEYS:
                norm = _normalize_pub_date(attr_map.get("content") or "")
                if norm:
                    self.dates.append(norm)
        elif tag == "time" and self._skip == 0 and self._boilerplate_depth == 0 and len(self.dates) < 4:
            norm = _normalize_pub_date(attr_map.get("datetime") or "")
            if norm:
                self.dates.append(norm)
        if tag == "title" and self._skip == 0:
            self.in_title = True

        if tag in _SKIP_TAGS:
            self._skip += 1
            return
        if self._skip > 0:
            return

        is_void = tag in _VOID_TAGS
        if self._boilerplate_depth > 0:
            if not is_void:
                self._boilerplate_depth += 1
            return
        if self._is_boilerplate_container(tag, attr_map):
            self._boilerplate_depth = 1
            return

        if not is_void and (tag in _CONTENT_ROOT_TAGS or attr_map.get("role", "").lower() == "main"):
            self._root_stack.append(tag)
            self._root_depth = len(self._root_stack)

        if tag == "table" and not self._in_table:
            self._in_table = True
            self._cur_table = []
        elif self._in_table and tag == "tr":
            self._cur_row = []
        elif self._in_table and tag in ("td", "th"):
            self._in_cell = True
            self._cur_cell = []
        elif tag in _BLOCK_TAGS:
            self._emit_newline()

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        if tag in _VOID_TAGS:
            return
        if tag in _SKIP_TAGS and self._skip > 0:
            self._skip -= 1
            return
        if self._skip > 0:
            return
        if self._boilerplate_depth > 0:
            self._boilerplate_depth -= 1
            return

        if self._in_table:
            if tag in ("td", "th") and self._in_cell:
                cell_text = re.sub(r"\s+", " ", " ".join(self._cur_cell)).strip()
                self._cur_row.append(cell_text[:80])
                self._cur_cell = []
                self._in_cell = False
            elif tag == "tr" and self._cur_row:
                if any(c for c in self._cur_row):
                    self._cur_table.append(self._cur_row)
                self._cur_row = []
            elif tag == "table":
                self._flush_table()
                self._in_table = False
                self._in_cell = False
                self._cur_cell = []
                self._cur_row = []
                self._cur_table = []
        elif tag in _BLOCK_TAGS:
            self._emit_newline()

        if self._root_stack and self._root_stack[-1] == tag:
            self._root_stack.pop()
            self._root_depth = len(self._root_stack)

    def _flush_table(self) -> None:
        rows = [r for r in self._cur_table if len(r) >= 2 and len(r) <= 6]
        if not (2 <= len(rows) <= 14):
            return
        formatted_rows = [" | ".join(c for c in row if c) for row in rows[:10]]
        formatted_rows = [r for r in formatted_rows if len(r) >= 12]
        if len(formatted_rows) >= 2:
            table_str = "; ".join(formatted_rows)
            if len(table_str) <= 600:
                self.tables.append(table_str)

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if not text:
            return
        if self.in_title and self._skip == 0:
            self.title += data
            return
        if self._skip > 0 or self._boilerplate_depth > 0:
            return
        if self._in_cell:
            self._cur_cell.append(text)
            return
        self._emit_chunk(text)

    @staticmethod
    def _join_chunks(chunks: list[str]) -> str:
        lines: list[str] = []
        current: list[str] = []
        for chunk in chunks:
            if chunk == "\n":
                if current:
                    lines.append(" ".join(current))
                    current = []
            else:
                current.append(chunk)
        if current:
            lines.append(" ".join(current))
        return "\n".join(lines)

    def body_text(self) -> str:
        root_text = self._join_chunks(self._root_chunks)
        if len(root_text) >= 250:
            return root_text
        return self._join_chunks(self.chunks)


def _extract_pub_date(parser: _TextExtractor, html: str, url: str) -> str:
    """Extract the freshest valid publication/modification date from HTML metadata, JSON-LD, or URL."""
    candidates: list[str] = list(parser.dates)
    if not candidates:
        for match in _JSONLD_DATE_RE.finditer(html or ""):
            norm = _normalize_pub_date(match.group(1))
            if norm:
                candidates.append(norm)
    if not candidates and url:
        um = _URL_DATE_RE.search(url)
        if um:
            y, mo, d = um.group(1), um.group(2), um.group(3)
            candidates.append(f"{y}-{mo}-{d}" if d else f"{y}-{mo}")
    if not candidates:
        return ""
    return max(candidates, key=_date_sort_key)


def is_paywall_or_empty(body_text: str) -> bool:
    """Detect paywall teasers, anti-bot interstitials, or empty pages before wasting LLM calls."""
    clean = re.sub(r"\s+", " ", body_text or "").strip()
    if len(clean) < 40:
        return True
    if len(clean) < 320 and _PAYWALL_RE.search(clean):
        return True
    return False


def strip_html_for_llm(
    html: str,
    url: str = "",
    *,
    max_chars: int = 8_000,
) -> tuple[str, str, str, tuple[str, ...], bool]:
    """Locally strip raw HTML to clean compact text for LLM extraction.

    Returns `(title, pub_date, stripped_text, tables, is_paywall)`.
    """
    parser = _TextExtractor()
    parser.feed(html or "")
    title = sanitize_passage(parser.title, max_chars=200)
    pub_date = _extract_pub_date(parser, html or "", url)
    body = _strip_invisible_unicode(parser.body_text())
    tables = tuple(sanitize_passage(t, max_chars=500) for t in parser.tables[:4])

    # Keep substantive lines and prune boilerplate/short nav stubs.
    kept_lines: list[str] = []
    seen_lines: set[str] = set()
    for raw_line in body.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if len(line) < 25 or _BOILERPLATE_RE.search(line):
            continue
        if sum(line.count(sep) for sep in ("|", "•", "›", "»")) >= 3:
            continue
        key = line.lower()
        if key in seen_lines:
            continue
        seen_lines.add(key)
        kept_lines.append(_INJECTION_PATTERNS.sub("[redacted]", line))

    clean_body = "\n".join(kept_lines)
    if tables:
        table_block = "\n".join(f"Table: {t}" for t in tables)
        clean_body = f"{clean_body}\n\n{table_block}" if clean_body else table_block

    paywall = is_paywall_or_empty(clean_body or body)
    if len(clean_body) > max_chars:
        clean_body = clean_body[: max_chars - 1].rsplit("\n", 1)[0].rstrip() + "\n…"
    return title, pub_date, clean_body, tables, paywall


def _is_prose_sentence(sentence: str) -> bool:
    """Filter out page navigation chrome, breadcrumbs, paywall notices, and bare headlines."""
    s = sentence.strip()
    if len(s) < 35:
        return False
    if _BOILERPLATE_RE.search(s):
        return False
    if not re.search(r"[.!?][\"'”’)\]]*$", s):
        return False
    if sum(s.count(sep) for sep in ("|", "•", "›", "»")) >= 2:
        return False
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'’.-]*", s)
    if len(words) < 6:
        return False
    alpha_words = [w for w in words if len(w) >= 3 and w[0].isalpha()]
    if len(alpha_words) >= 8:
        capitalized = sum(1 for w in alpha_words if w[0].isupper())
        if capitalized / len(alpha_words) > 0.60:
            return False
    return True


def _extract_relevant_passage(
    page_text: str,
    claim: str,
    max_chars: int = 520,
    *,
    query: str = "",
    tables: Sequence[str] = (),
    authority_tier: int = 3,
    min_overlap: int | None = None,
) -> str:
    """Extract the highest-signal prose or table passage with a hard relevance floor on real web pages."""
    target_tokens = _extract_tokens(f"{claim} {query}")
    entity_tokens = _rare_entity_tokens(f"{claim} {query}")
    blocks = [b.strip() for b in re.split(r"\n+", page_text or "") if b.strip()]
    # (score, entity_hits, length, -flat_idx, sentences, local_idx, is_table)
    scored: list[tuple[float, int, int, int, list[str], int, bool]] = []
    flat_idx = 0
    for block in blocks:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", block) if s.strip()]
        for local_idx, sent in enumerate(sentences):
            flat_idx += 1
            if not _is_prose_sentence(sent):
                continue
            words = _extract_tokens(sent)
            overlap = len(words & target_tokens)
            ent_hits = len(words & entity_tokens)
            metric_bonus = 0.35 if (_METRIC_RE.search(sent) and (overlap > 0 or ent_hits > 0)) else 0.0
            score = overlap + ent_hits * 0.5 + metric_bonus
            scored.append((score, ent_hits, min(len(sent), 240), -flat_idx, sentences, local_idx, False))

    for t_idx, table_str in enumerate(tables or ()):
        clean_t = table_str.strip()
        if len(clean_t) < 25:
            continue
        words = _extract_tokens(clean_t)
        overlap = len(words & target_tokens)
        ent_hits = len(words & entity_tokens)
        if overlap >= 1 or ent_hits >= 1:
            score = overlap + ent_hits * 0.5 + 0.5
            scored.append((score, ent_hits, min(len(clean_t), 240), -(flat_idx + t_idx + 1), [clean_t], 0, True))

    if not scored:
        return ""

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    best_score, best_ent, _, _, best_sentences, best_idx, best_is_table = scored[0]

    # Gate 2 Hard Relevance Floor: never emit a 0-overlap random sentence from a multi-sentence web page.
    floor = min_overlap if min_overlap is not None else (1 if (len(scored) >= 4 and len(target_tokens) >= 3) else 0)
    if best_score < floor and best_ent == 0:
        return ""

    if best_is_table:
        return sanitize_passage(f"Table data: {best_sentences[0]}", max_chars=max_chars)

    chosen: list[str] = []
    if (
        best_idx > 0
        and _ANAPHORIC_START_RE.match(best_sentences[best_idx])
        and _is_prose_sentence(best_sentences[best_idx - 1])
    ):
        chosen.append(best_sentences[best_idx - 1])
    chosen.append(best_sentences[best_idx])
    if best_idx + 1 < len(best_sentences) and _is_prose_sentence(best_sentences[best_idx + 1]):
        chosen.append(best_sentences[best_idx + 1])

    # For Tier 1 primary sources, optionally append a distinct second high-scoring sentence (e.g. caveats/metrics).
    if authority_tier == 1 and len(" ".join(chosen)) < max_chars - 160:
        for alt_score, _ae, _al, _af, alt_sents, alt_idx, alt_tbl in scored[1:8]:
            if alt_score < 2.0 or alt_tbl:
                continue
            alt_sent = alt_sents[alt_idx]
            if alt_sent in chosen:
                continue
            candidate = " ".join(chosen) + " [...] " + alt_sent
            if len(candidate) <= max_chars + 100:
                return sanitize_passage(candidate, max_chars=max(max_chars, 600))
            break

    return sanitize_passage(" ".join(chosen), max_chars=max_chars)


def evaluate_extracted_result(
    url: str,
    passage: str,
    claim: str,
    query: str,
    existing_passages: Sequence[str],
    existing_records: Sequence[EvidenceRecord] = (),
) -> ResultDecision:
    """Gate 2/3: Deterministic per-result accept/borderline/drop decision before verification."""
    tier = host_authority_tier(url, claim)
    if not passage or len(passage.strip()) < 35:
        return ResultDecision("drop", "drop_empty_or_low_relevance", 0.0, tier)
    if _is_duplicate_evidence(passage, existing_passages):
        return ResultDecision("drop", "drop_duplicate_syndication", 0.0, tier)
    if is_paraphrase_duplicate(passage, tier, existing_records):
        return ResultDecision("drop", "drop_duplicate_paraphrase", 0.0, tier)

    target_tokens = _extract_tokens(f"{claim} {query}")
    passage_tokens = _extract_tokens(passage)
    overlap = len(passage_tokens & target_tokens)
    score = round(overlap + ({1: 2.0, 2: 1.0, 3: 0.3}.get(tier, 0.0)), 3)
    if overlap == 0 and len(target_tokens) >= 4:
        return ResultDecision("borderline", "borderline_low_lexical_overlap", score, tier)
    return ResultDecision("accept", "accept_grounded", score, tier)


def _trigrams(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(words) < 3:
        return set(words)
    return {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}


def _is_duplicate_evidence(passage: str, existing_passages: Sequence[str], threshold: float = 0.55) -> bool:
    cand = _trigrams(passage)
    if not cand:
        return True
    for prev in existing_passages:
        other = _trigrams(prev)
        if not other:
            continue
        overlap = len(cand & other) / max(1, min(len(cand), len(other)))
        if overlap >= threshold:
            return True
    return False


def is_paraphrase_duplicate(
    passage: str,
    authority_tier: int,
    existing_records: Sequence[EvidenceRecord],
) -> bool:
    """Cluster Tier 3 secondary articles paraphrasing the exact same quantitative metrics + named entity."""
    if authority_tier < 3 or not existing_records:
        return False
    cand_metrics = {m.lower().replace(" ", "") for m in _METRIC_RE.findall(passage)}
    if len(cand_metrics) < 2:
        return False
    cand_entities = _rare_entity_tokens(passage)
    if not cand_entities:
        return False
    for rec in existing_records:
        prev_metrics = {m.lower().replace(" ", "") for m in _METRIC_RE.findall(rec.passage)}
        if len(cand_metrics & prev_metrics) >= 2:
            prev_entities = _rare_entity_tokens(rec.passage)
            if cand_entities & prev_entities:
                return True
    return False


def is_duplicate_claim(claim: str, existing_claims: Sequence[str], *, threshold: float = 0.55) -> bool:
    """Detect follow-up claims that repeat an already-researched or already-failed claim."""
    words = [w for w in re.findall(r"[a-z0-9]+", (claim or "").lower()) if len(w) > 2]
    if not words:
        return True
    cand_set = set(words)
    cand_tri = _trigrams(claim)
    for prev in existing_claims:
        p_words = [w for w in re.findall(r"[a-z0-9]+", (prev or "").lower()) if len(w) > 2]
        if not p_words:
            continue
        p_set = set(p_words)
        token_overlap = len(cand_set & p_set) / max(1, min(len(cand_set), len(p_set)))
        if token_overlap >= 0.72:
            return True
        p_tri = _trigrams(prev)
        if cand_tri and p_tri:
            tri_overlap = len(cand_tri & p_tri) / max(1, min(len(cand_tri), len(p_tri)))
            if tri_overlap >= threshold:
                return True
    return False
