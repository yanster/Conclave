"""SearXNG search client (JSON-first + HTML fallback), SSRF-safe document fetcher, and SQLite WAL cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import gzip
from html.parser import HTMLParser
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
import threading
import time
from typing import Any, Callable, Iterator, Protocol, Sequence
import urllib.error
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
import zlib

from .extract import (
    _LOW_SIGNAL_HOSTS,
    _SKIP_EXTENSIONS,
    _VOID_TAGS,
    _TextExtractor,
    _base_host,
    _extract_pub_date,
    _normalize_pub_date,
    canonicalize_url,
    host_authority_tier,
    is_junk_url,
    is_paywall_or_empty,
    rewrite_arxiv_url,
    strip_html_for_llm,
)
from .types import DEFAULT_SEARXNG_URL, EXTRACTOR_VERSION, FetchResult, SearchHit

_CHARSET_META_RE = re.compile(rb'<meta[^>]+charset=["\']?\s*([A-Za-z0-9._-]+)', re.IGNORECASE)
_SQLITE_HEADER = b"SQLite format 3\x00"


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return bool(
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_public_url(url: str, *, allow_hosts: Sequence[str] = ()) -> None:
    """Enforce SSRF protection: allow only http/https to public routable IPs (unless explicitly allowlisted)."""
    parts = urlsplit((url or "").strip())
    if parts.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Blocked non-HTTP URL scheme: {parts.scheme!r}")
    host = (parts.hostname or "").strip().lower()
    if not host:
        raise ValueError("Blocked URL with empty hostname.")
    allowed = {h.strip().lower() for h in allow_hosts if h}
    if host in allowed:
        return
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError(f"Blocked local hostname: {host}")
    # Direct IP literal check before DNS
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if _is_forbidden_ip(host):
            raise ValueError(f"Blocked private/loopback IP address: {host}")
        return
    try:
        infos = socket.getaddrinfo(host, parts.port or (443 if parts.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise OSError(f"DNS lookup failed for {host}: {exc}") from exc
    if not infos:
        raise OSError(f"DNS returned no addresses for {host}")
    for info in infos:
        sockaddr = info[4]
        if sockaddr and _is_forbidden_ip(sockaddr[0]):
            raise ValueError(f"Blocked URL resolving to private/loopback IP ({sockaddr[0]}): {host}")


class _SafeRedirectHandler(HTTPRedirectHandler):
    """Validate every HTTP redirect target against SSRF rules and enforce a strict hop cap."""

    def __init__(self, *, allow_hosts: Sequence[str] = (), max_redirects: int = 4) -> None:
        super().__init__()
        self._allow_hosts = tuple(allow_hosts)
        self._max_redirects = max_redirects

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        hops = getattr(req, "_conclave_hops", 0) + 1
        if hops > self._max_redirects:
            raise urllib.error.HTTPError(newurl, code, "Too many redirects", headers, fp)
        validate_public_url(newurl, allow_hosts=self._allow_hosts)
        next_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if next_req is not None:
            next_req._conclave_hops = hops
        return next_req


def _decode_http_body(raw: bytes, content_type: str, content_encoding: str, max_bytes: int) -> str:
    data = raw
    enc = (content_encoding or "").lower()
    if "gzip" in enc:
        try:
            data = gzip.decompress(raw)[:max_bytes]
        except Exception:
            data = raw
    elif "deflate" in enc:
        try:
            data = zlib.decompress(raw)[:max_bytes]
        except Exception:
            try:
                data = zlib.decompress(raw, -zlib.MAX_WBITS)[:max_bytes]
            except Exception:
                data = raw

    charset = ""
    ct_match = re.search(r"charset\s*=\s*['\"]?([A-Za-z0-9._-]+)", content_type or "", re.IGNORECASE)
    if ct_match:
        charset = ct_match.group(1)
    else:
        meta_match = _CHARSET_META_RE.search(data[:4096])
        if meta_match:
            charset = meta_match.group(1).decode("ascii", errors="ignore")
    if charset:
        try:
            return data.decode(charset, errors="replace")
        except LookupError:
            pass
    return data.decode("utf-8", errors="replace")


class ResearchCache:
    """Thread-safe SQLite WAL cache for SearXNG hits, stripped pages, negative TTLs, and domain cooldowns.

    Initializes the SQLite file lazily on first write (unless an existing SQLite DB is already present)
    so degraded/empty runs never leave stray cache files behind.
    """

    def __init__(
        self,
        path: Path | None,
        *,
        search_ttl_s: float = 6 * 3600.0,
        page_ttl_s: float = 24 * 3600.0,
        negative_ttl_s: float = 15 * 60.0,
        timeout_ttl_s: float = 3 * 60.0,
    ) -> None:
        self.path = path
        self.search_ttl_s = max(0.0, float(search_ttl_s))
        self.page_ttl_s = max(0.0, float(page_ttl_s))
        self.negative_ttl_s = max(0.0, float(negative_ttl_s))
        self.timeout_ttl_s = max(0.0, float(timeout_ttl_s))
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        # In-memory mirrors when path is None or for fast reads
        self._mem_searches: dict[tuple[str, int], tuple[list[dict[str, Any]], float]] = {}
        self._mem_pages: dict[str, tuple[dict[str, Any], float]] = {}
        self._mem_domain_health: dict[str, tuple[int, str, float]] = {}
        if self.path is not None and self.path.is_file():
            self._maybe_open_existing()

    def _maybe_open_existing(self) -> None:
        if self.path is None or not self.path.is_file():
            return
        try:
            head = self.path.read_bytes()[:16]
        except OSError:
            return
        if head == _SQLITE_HEADER:
            self._ensure_conn_locked()
            return
        # Legacy JSON cache migration: load valid entries into memory; upgrade on next write.
        if head.lstrip().startswith(b"{"):
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                return
            if not isinstance(data, dict):
                return
            now = time.time()
            for k, entry in (data.get("searches") or {}).items():
                if isinstance(k, str) and isinstance(entry, dict) and isinstance(entry.get("urls"), list):
                    ts = float(entry.get("ts") or 0.0)
                    exp = ts + self.search_ttl_s
                    if exp > now and entry["urls"]:
                        hits = [{"url": u, "canonical_url": canonicalize_url(u)} for u in entry["urls"] if isinstance(u, str)]
                        self._mem_searches[(k, 1)] = (hits, exp)
            for k, entry in (data.get("pages") or {}).items():
                if isinstance(k, str) and isinstance(entry, dict) and isinstance(entry.get("item"), dict):
                    ts = float(entry.get("ts") or 0.0)
                    exp = ts + self.page_ttl_s
                    if exp > now:
                        self._mem_pages[canonicalize_url(k) or k] = (dict(entry["item"]), exp)

    def _ensure_conn_locked(self) -> sqlite3.Connection | None:
        if self.path is None:
            return None
        if self._conn is not None:
            return self._conn
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.is_file():
                head = self.path.read_bytes()[:16]
                if head and head != _SQLITE_HEADER:
                    self.path.unlink(missing_ok=True)
            conn = sqlite3.connect(str(self.path), timeout=5.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS search_cache (
                    query_norm TEXT NOT NULL,
                    pageno     INTEGER NOT NULL DEFAULT 1,
                    hits_json  TEXT NOT NULL,
                    fetched_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    PRIMARY KEY (query_norm, pageno)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS page_cache (
                    canonical_url     TEXT PRIMARY KEY,
                    url               TEXT NOT NULL,
                    status            TEXT NOT NULL,
                    http_code         INTEGER NOT NULL DEFAULT 0,
                    extractor_version INTEGER NOT NULL,
                    item_json         TEXT NOT NULL,
                    fetched_at        REAL NOT NULL,
                    expires_at        REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS domain_health (
                    host              TEXT PRIMARY KEY,
                    consecutive_fails INTEGER NOT NULL DEFAULT 0,
                    last_status       TEXT NOT NULL,
                    cooldown_until    REAL NOT NULL DEFAULT 0.0,
                    updated_at        REAL NOT NULL
                )
                """
            )
            conn.commit()
            self._conn = conn
            return conn
        except Exception:
            return None

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    @staticmethod
    def _norm_query(query: str) -> str:
        return " ".join((query or "").split()).lower()

    def get_search_hits(self, query: str, limit: int, *, pageno: int = 1) -> list[SearchHit] | None:
        if self.search_ttl_s <= 0:
            return None
        key = self._norm_query(query)
        now = time.time()
        with self._lock:
            mem = self._mem_searches.get((key, pageno))
            if mem is not None:
                raw_hits, exp = mem
                if exp > now and raw_hits:
                    return [self._hit_from_dict(h) for h in raw_hits[:limit]]
                self._mem_searches.pop((key, pageno), None)
            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        "SELECT hits_json, expires_at FROM search_cache WHERE query_norm = ? AND pageno = ?",
                        (key, pageno),
                    ).fetchone()
                    if row:
                        hits_json, exp = row
                        if float(exp) > now:
                            parsed = json.loads(hits_json)
                            if isinstance(parsed, list) and parsed:
                                self._mem_searches[(key, pageno)] = (parsed, float(exp))
                                return [self._hit_from_dict(h) for h in parsed[:limit]]
                        else:
                            self._conn.execute(
                                "DELETE FROM search_cache WHERE query_norm = ? AND pageno = ?",
                                (key, pageno),
                            )
                            self._conn.commit()
                except Exception:
                    pass
        return None

    def put_search_hits(self, query: str, hits: Sequence[SearchHit], *, pageno: int = 1) -> None:
        if not hits or self.search_ttl_s <= 0:
            return
        key = self._norm_query(query)
        now = time.time()
        exp = now + self.search_ttl_s
        serialized = [self._hit_to_dict(h) for h in hits]
        with self._lock:
            self._mem_searches[(key, pageno)] = (serialized, exp)
            conn = self._ensure_conn_locked()
            if conn is not None:
                try:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO search_cache (query_norm, pageno, hits_json, fetched_at, expires_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (key, pageno, json.dumps(serialized, ensure_ascii=False), now, exp),
                    )
                    conn.commit()
                except Exception:
                    pass

    def invalidate_searches(self, queries: Sequence[str]) -> None:
        if not queries:
            return
        with self._lock:
            keys = [self._norm_query(q) for q in queries if q]
            for k in keys:
                for mk in [pair for pair in self._mem_searches if pair[0] == k]:
                    self._mem_searches.pop(mk, None)
            if self._conn is not None:
                try:
                    for k in keys:
                        self._conn.execute("DELETE FROM search_cache WHERE query_norm = ?", (k,))
                    self._conn.commit()
                except Exception:
                    pass

    def get_page(self, url: str) -> tuple[dict[str, Any] | None, str | None]:
        """Return `(cached_item_or_None, cached_status_or_None)` distinguishing cache miss from negative cache."""
        if self.page_ttl_s <= 0:
            return None, None
        canon = canonicalize_url(url) or url
        now = time.time()
        with self._lock:
            mem = self._mem_pages.get(canon)
            if mem is not None:
                item, exp = mem
                if exp > now:
                    status = str(item.get("_cache_status") or "ok")
                    if status == "ok":
                        out = {k: v for k, v in item.items() if k != "_cache_status"}
                        return out, "ok"
                    return None, status
                self._mem_pages.pop(canon, None)
            if self._conn is not None:
                try:
                    row = self._conn.execute(
                        """
                        SELECT status, extractor_version, item_json, expires_at
                        FROM page_cache WHERE canonical_url = ?
                        """,
                        (canon,),
                    ).fetchone()
                    if row:
                        status, ext_ver, item_json, exp = row
                        if float(exp) > now and int(ext_ver) == EXTRACTOR_VERSION:
                            if status == "ok":
                                item = json.loads(item_json)
                                if isinstance(item, dict):
                                    self._mem_pages[canon] = ({**item, "_cache_status": "ok"}, float(exp))
                                    return dict(item), "ok"
                            else:
                                self._mem_pages[canon] = ({"_cache_status": status}, float(exp))
                                return None, str(status)
                        else:
                            self._conn.execute("DELETE FROM page_cache WHERE canonical_url = ?", (canon,))
                            self._conn.commit()
                except Exception:
                    pass
        return None, None

    def put_page(
        self,
        url: str,
        item: dict[str, Any] | None,
        *,
        status: str = "ok",
        http_code: int = 200,
    ) -> None:
        if self.page_ttl_s <= 0:
            return
        canon = canonicalize_url(url) or url
        now = time.time()
        if status == "ok" and item:
            ttl = self.page_ttl_s
            payload = dict(item)
        elif status == "timeout":
            ttl = min(self.timeout_ttl_s, self.page_ttl_s)
            payload = {}
        elif status in ("blocked", "paywall", "empty", "unsupported"):
            ttl = min(self.negative_ttl_s, self.page_ttl_s)
            payload = {}
        else:
            return
        if ttl <= 0:
            return
        exp = now + ttl
        with self._lock:
            self._mem_pages[canon] = ({**payload, "_cache_status": status}, exp)
            conn = self._ensure_conn_locked()
            if conn is not None:
                try:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO page_cache
                        (canonical_url, url, status, http_code, extractor_version, item_json, fetched_at, expires_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            canon,
                            url,
                            status,
                            int(http_code),
                            EXTRACTOR_VERSION,
                            json.dumps(payload, ensure_ascii=False),
                            now,
                            exp,
                        ),
                    )
                    conn.commit()
                except Exception:
                    pass

    def record_domain_outcome(self, url: str, status: str) -> None:
        host = _base_host(url)
        if not host:
            return
        now = time.time()
        with self._lock:
            fails, _prev_status, _until = self._mem_domain_health.get(host, (0, "", 0.0))
            if status == "ok":
                new_fails = 0
                cooldown_until = 0.0
            elif status in ("blocked", "timeout"):
                new_fails = fails + 1
                if new_fails >= 2:
                    cooldown_s = 600.0 if status == "blocked" else 180.0
                    cooldown_until = now + cooldown_s
                else:
                    cooldown_until = 0.0
            else:
                return
            self._mem_domain_health[host] = (new_fails, status, cooldown_until)
            if self._conn is not None:
                try:
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO domain_health
                        (host, consecutive_fails, last_status, cooldown_until, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (host, new_fails, status, cooldown_until, now),
                    )
                    self._conn.commit()
                except Exception:
                    pass

    def get_cooldown_hosts(self) -> set[str]:
        now = time.time()
        cooled: set[str] = set()
        with self._lock:
            for host, (_fails, _st, until) in self._mem_domain_health.items():
                if until > now:
                    cooled.add(host)
            if self._conn is not None:
                try:
                    for (host,) in self._conn.execute(
                        "SELECT host FROM domain_health WHERE cooldown_until > ?", (now,)
                    ).fetchall():
                        cooled.add(str(host))
                except Exception:
                    pass
        return cooled

    @staticmethod
    def _hit_to_dict(hit: SearchHit) -> dict[str, Any]:
        return {
            "url": hit.url,
            "canonical_url": hit.canonical_url or canonicalize_url(hit.url),
            "title": hit.title,
            "snippet": hit.snippet,
            "date": hit.date,
            "engines": list(hit.engines),
            "score": hit.score,
        }

    @staticmethod
    def _hit_from_dict(data: Any) -> SearchHit:
        if isinstance(data, str):
            return SearchHit(url=data, canonical_url=canonicalize_url(data))
        if not isinstance(data, dict):
            return SearchHit(url="")
        url = str(data.get("url") or "").strip()
        engines = tuple(str(e) for e in (data.get("engines") or []) if isinstance(e, str))
        return SearchHit(
            url=url,
            canonical_url=str(data.get("canonical_url") or canonicalize_url(url)),
            title=str(data.get("title") or "").strip(),
            snippet=str(data.get("snippet") or "").strip(),
            date=str(data.get("date") or "").strip(),
            engines=engines,
            score=float(data.get("score") or 0.0),
        )


class SourceFetcher(Protocol):
    def search_and_read(self, query: str, limit: int = 2) -> list[dict[str, str]]: ...


class ReplayFetcher:
    """Deterministic offline source fixture for testing and replaying saved research runs."""

    def __init__(self, sources: Sequence[dict[str, str]]) -> None:
        self.sources = list(sources)
        self.queries_seen: list[str] = []

    def search_and_read(self, query: str, limit: int = 2) -> list[dict[str, str]]:
        self.queries_seen.append(query)
        q_words = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        ranked: list[tuple[int, dict[str, str]]] = []
        for src in self.sources:
            hay = f"{src.get('query', '')} {src.get('title', '')} {src.get('passage', '')}".lower()
            overlap = sum(1 for w in q_words if w in hay)
            if overlap > 0 or not q_words:
                ranked.append((overlap, src))
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        return [item[1] for item in ranked[:limit]]


class _SearxngResultParser(HTMLParser):
    """Extract SearchHits (URL, title, snippet, date) from SearXNG HTML result articles."""

    _IGNORE_LINK_CLASSES = frozenset({"cache_link", "proxied_link"})

    def __init__(self) -> None:
        super().__init__()
        self._article_depth = 0
        self._cur_url = ""
        self._cur_title: list[str] = []
        self._cur_h3_title: list[str] = []
        self._cur_snippet: list[str] = []
        self._cur_date = ""
        self._in_title_link = False
        self._in_h3 = False
        self._in_snippet = False
        self._snippet_depth = 0
        self.hits: list[SearchHit] = []
        self.urls: list[str] = []

    def _flush_article(self) -> None:
        if self._cur_url and self._cur_url not in self.urls:
            self.urls.append(self._cur_url)
            title_parts = self._cur_h3_title if self._cur_h3_title else self._cur_title
            self.hits.append(
                SearchHit(
                    url=self._cur_url,
                    canonical_url=canonicalize_url(self._cur_url),
                    title=re.sub(r"\s+", " ", " ".join(title_parts)).strip()[:220],
                    snippet=re.sub(r"\s+", " ", " ".join(self._cur_snippet)).strip()[:400],
                    date=self._cur_date,
                )
            )
        self._cur_url = ""
        self._cur_title = []
        self._cur_h3_title = []
        self._cur_snippet = []
        self._cur_date = ""
        self._in_title_link = False
        self._in_h3 = False
        self._in_snippet = False
        self._snippet_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        classes = set((attr_map.get("class") or "").split())
        if tag == "article":
            if self._article_depth > 0:
                self._article_depth += 1
            elif "result" in classes:
                self._article_depth = 1
                self._cur_url = ""
                self._cur_title = []
                self._cur_h3_title = []
                self._cur_snippet = []
                self._cur_date = ""
        elif self._article_depth > 0:
            if tag == "h3":
                self._in_h3 = True
            if tag == "a" and not self._cur_url:
                if classes & self._IGNORE_LINK_CLASSES:
                    return
                href = attr_map.get("href") or ""
                if href.startswith(("http://", "https://")):
                    self._cur_url = href
                    self._in_title_link = True
            elif tag == "p" and "content" in classes and not self._in_snippet:
                self._in_snippet = True
                self._snippet_depth = 1
            elif self._in_snippet and tag not in _VOID_TAGS:
                self._snippet_depth += 1
            elif tag == "time" and not self._cur_date:
                self._cur_date = _normalize_pub_date(attr_map.get("datetime") or "")

    def handle_endtag(self, tag: str) -> None:
        if self._article_depth <= 0 or tag in _VOID_TAGS:
            return
        if tag == "h3":
            self._in_h3 = False
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
        if self._in_snippet:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                self._in_snippet = False
                self._snippet_depth = 0
        if tag == "article":
            self._article_depth -= 1
            if self._article_depth == 0:
                self._flush_article()

    def handle_data(self, data: str) -> None:
        if self._article_depth <= 0:
            return
        text = data.strip()
        if not text:
            return
        if self._in_h3:
            self._cur_h3_title.append(text)
        elif self._in_title_link:
            self._cur_title.append(text)
        elif self._in_snippet:
            self._cur_snippet.append(text)


def _resolve_searxng_url(searxng_url: str | None) -> str:
    if searxng_url is not None:
        return searxng_url.strip().rstrip("/")
    for env_key in ("CONCLAVE_SEARXNG_URL", "SEARXNG_URL"):
        if env_key in os.environ:
            return os.environ[env_key].strip().rstrip("/")
    return DEFAULT_SEARXNG_URL


class PublicWebFetcher:
    """SearXNG-first search client + SSRF-hardened page reader with SQLite WAL cache."""

    def __init__(
        self,
        timeout: float = 5.5,
        user_agent: str = "Mozilla/5.0 (compatible; ConclaveResearch/0.2)",
        searxng_url: str | None = None,
        cache_path: str | Path | None = None,
        cache_ttl_s: float = 24 * 3600.0,
        search_batch_size: int = 2,
        search_pause_s: float = 1.5,
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent
        self.searxng_url = _resolve_searxng_url(searxng_url)
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self.search_batch_size = max(1, int(search_batch_size))
        self.search_pause_s = max(0.0, float(search_pause_s))
        self._diag_lock = threading.Lock()
        self._last_search_notes: dict[str, str] = {}
        self._last_search_degraded: dict[str, bool] = {}
        self._json_supported: bool = True
        self._cache = ResearchCache(
            self.cache_path,
            search_ttl_s=min(self.cache_ttl_s, 6 * 3600.0) if self.cache_ttl_s > 0 else 0.0,
            page_ttl_s=self.cache_ttl_s,
        )

    def close(self) -> None:
        self._cache.close()

    def get_cached_search_hits(self, query: str, limit: int, *, pageno: int = 1) -> list[SearchHit] | None:
        return self._cache.get_search_hits(query, limit, pageno=pageno)

    def get_cached_search_urls(self, query: str, limit: int) -> list[str] | None:
        hits = self._cache.get_search_hits(query, limit, pageno=1)
        return [h.url for h in hits] if hits is not None else None

    def _put_cached_search_hits(self, query: str, hits: Sequence[SearchHit], *, pageno: int = 1) -> None:
        self._cache.put_search_hits(query, hits, pageno=pageno)

    def invalidate_search_cache(self, queries: Sequence[str]) -> None:
        """Evict cached search results for queries whose returned pages proved irrelevant/junk."""
        self._cache.invalidate_searches(queries)

    def get_cached_page(self, url: str) -> dict[str, Any] | None:
        item, status = self._cache.get_page(url)
        return item if status == "ok" else None

    def get_cooldown_hosts(self) -> set[str]:
        return self._cache.get_cooldown_hosts()

    def _record_search_note(self, query: str, note: str) -> None:
        with self._diag_lock:
            self._last_search_notes[query] = note

    def pop_search_note(self, query: str) -> str:
        with self._diag_lock:
            return self._last_search_notes.pop(query, "")

    def search_note(self, query: str) -> str:
        with self._diag_lock:
            return self._last_search_notes.get(query, "")

    def _searxng_allow_hosts(self) -> tuple[str, ...]:
        if not self.searxng_url:
            return ()
        host = (urlsplit(self.searxng_url).hostname or "").strip().lower()
        return (host,) if host else ()

    def _get(self, url: str, max_bytes: int = 512_000, *, allow_searxng_host: bool = False) -> str:
        allow_hosts = self._searxng_allow_hosts() if allow_searxng_host else ()
        validate_public_url(url, allow_hosts=allow_hosts)
        opener = build_opener(_SafeRedirectHandler(allow_hosts=allow_hosts, max_redirects=4))
        req = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml,application/json;q=0.9,text/plain;q=0.8,*/*;q=0.5",
                "Accept-Encoding": "gzip, deflate",
                "Accept-Language": "en-US,en;q=0.9",
            },
        )
        with opener.open(req, timeout=self.timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            if "text" not in ctype and "html" not in ctype and "json" not in ctype and "xml" not in ctype:
                return ""
            raw = resp.read(max_bytes)
            cenc = resp.headers.get("Content-Encoding", "")
            return _decode_http_body(raw, ctype, cenc, max_bytes)

    def _call_get(self, url: str, *, allow_searxng_host: bool = False) -> str:
        """Invoke `_get` while preserving compatibility with test mocks taking a single `(url)` argument."""
        if "_get" in self.__dict__:
            return self._get(url)
        return self._get(url, allow_searxng_host=allow_searxng_host)

    def _search_searxng_hits(
        self,
        query: str,
        limit: int,
        *,
        pageno: int = 1,
        categories: str = "",
    ) -> list[SearchHit]:
        # Support tests that directly monkeypatch `_search_searxng_urls`.
        if "_search_searxng_urls" in self.__dict__:
            urls = self._search_searxng_urls(query, limit) if pageno == 1 else self._search_searxng_urls(query, limit)
            return [SearchHit(url=u, canonical_url=canonicalize_url(u)) for u in urls if u]

        base = self.searxng_url
        endpoint = base if base.endswith("/search") else f"{base}/search"
        searxng_host = urlsplit(base).netloc.lower()

        for attempt in range(2):
            params: dict[str, Any] = {"q": query}
            if self._json_supported:
                params["format"] = "json"
            if pageno > 1:
                params["pageno"] = pageno
            if categories:
                params["categories"] = categories
            url = f"{endpoint}?" + urlencode(params)

            try:
                body = self._call_get(url, allow_searxng_host=True)
            except urllib.error.HTTPError as exc:
                if self._json_supported and exc.code in (400, 403, 406):
                    # SearXNG instance has format=json disabled; remember and fall back to HTML cleanly.
                    self._json_supported = False
                    params.pop("format", None)
                    url = f"{endpoint}?" + urlencode(params)
                    body = self._call_get(url, allow_searxng_host=True)
                else:
                    raise

            if 'id="challenge-form"' in body:
                raise OSError("The public search provider requested browser verification.")

            raw_hits: list[SearchHit] = []
            unresponsive: list[str] = []
            if body.lstrip().startswith("{"):
                try:
                    data = json.loads(body)
                    if isinstance(data, dict):
                        for item in data.get("results") or []:
                            if not isinstance(item, dict) or not isinstance(item.get("url"), str):
                                continue
                            u = item["url"].strip()
                            if not u:
                                continue
                            engs = item.get("engines")
                            if isinstance(engs, list):
                                engines = tuple(str(e) for e in engs if isinstance(e, str))
                            elif isinstance(item.get("engine"), str):
                                engines = (item["engine"],)
                            else:
                                engines = ()
                            raw_date = str(item.get("publishedDate") or item.get("pubdate") or "")
                            raw_hits.append(
                                SearchHit(
                                    url=u,
                                    canonical_url=canonicalize_url(u),
                                    title=str(item.get("title") or "").strip()[:220],
                                    snippet=str(item.get("content") or item.get("snippet") or "").strip()[:400],
                                    date=_normalize_pub_date(raw_date),
                                    engines=engines,
                                    score=float(item.get("score") or 0.0),
                                )
                            )
                        for item in data.get("unresponsive_engines") or []:
                            if isinstance(item, (list, tuple)) and item:
                                unresponsive.append(f"{item[0]}({item[1]})" if len(item) > 1 else str(item[0]))
                            elif isinstance(item, str):
                                unresponsive.append(item)
                except ValueError:
                    pass
            else:
                parser = _SearxngResultParser()
                parser.feed(body)
                raw_hits = parser.hits
                alerts = re.findall(
                    r'class="[^"]*(?:error|alert|warning|empty)[^"]*"[^>]*>\s*([^<]{2,120})',
                    body,
                    re.IGNORECASE,
                )
                for msg in alerts:
                    clean_msg = re.sub(r"\s+", " ", msg).strip()
                    if clean_msg and clean_msg not in unresponsive:
                        unresponsive.append(clean_msg)

            rate_limited = any(
                any(tok in msg.lower() for tok in ("captcha", "too many requests", "rate", "suspended"))
                for msg in unresponsive
            )
            with self._diag_lock:
                self._last_search_degraded[query] = rate_limited

            filtered: list[SearchHit] = []
            seen_urls_local: set[str] = set()
            skipped_ext = 0
            for hit in raw_hits:
                parts = urlsplit(hit.url)
                host = parts.netloc.lower()
                if not host or host == searxng_host:
                    continue
                if parts.path.lower().endswith(_SKIP_EXTENSIONS) and rewrite_arxiv_url(hit.url) is None:
                    skipped_ext += 1
                    continue
                junk, _reason = is_junk_url(hit.url)
                if junk:
                    continue
                canon = hit.canonical_url or canonicalize_url(hit.url)
                if hit.url in seen_urls_local or (canon and canon in seen_urls_local):
                    continue
                seen_urls_local.add(hit.url)
                if canon:
                    seen_urls_local.add(canon)
                filtered.append(hit)
                if len(filtered) >= limit:
                    break

            if filtered:
                return filtered
            if attempt == 0 and not raw_hits and not rate_limited:
                time.sleep(0.5)
                continue
            if not body.strip():
                self._record_search_note(query, "empty HTTP response from SearXNG")
            elif raw_hits and skipped_ext == len(raw_hits):
                self._record_search_note(query, f"all {len(raw_hits)} results were non-HTML documents (PDF/Office)")
            elif unresponsive:
                self._record_search_note(query, f"0 hits; SearXNG reported: {', '.join(unresponsive[:4])}")
            else:
                self._record_search_note(query, f"SearXNG returned 0 results ({len(body)} bytes)")
            return []
        return []

    def _search_searxng_urls(self, query: str, limit: int, *, pageno: int = 1) -> list[str]:
        return [h.url for h in self._search_searxng_hits(query, limit, pageno=pageno)]

    def search_hits(
        self,
        query: str,
        limit: int,
        *,
        pageno: int = 1,
        categories: str = "",
    ) -> list[SearchHit]:
        """Search via SearXNG (JSON-first, HTML fallback) and return normalized SearchHit objects."""
        # Preserve compatibility when tests monkeypatch `_search_urls` directly.
        if "_search_urls" in self.__dict__:
            urls = self._search_urls(query, limit) if pageno == 1 else self._search_urls(query, limit, pageno=pageno)
            return [SearchHit(url=u, canonical_url=canonicalize_url(u)) for u in urls if u]

        if pageno == 1 and not categories:
            cached = self.get_cached_search_hits(query, limit, pageno=1)
            if cached is not None:
                return cached

        if self.searxng_url:
            hits = self._search_searxng_hits(query, limit, pageno=pageno, categories=categories)
            with self._diag_lock:
                degraded = self._last_search_degraded.pop(query, False)
            if pageno == 1 and not categories and hits and not degraded:
                self._put_cached_search_hits(query, hits, pageno=1)
            return hits

        # Fallback only when SearXNG is explicitly disabled (searxng_url == "").
        url = "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
        html = self._call_get(url)
        if 'id="challenge-form"' in html:
            raise OSError("The public search provider requested browser verification.")
        hits: list[SearchHit] = []
        seen_local: set[str] = set()
        for href in re.findall(r'href="([^"]+)"', html):
            if "uddg=" in href:
                qs = parse_qs(urlsplit(href).query)
                target = unquote(qs.get("uddg", [""])[0])
            elif href.startswith("http"):
                target = href
            else:
                continue
            parts = urlsplit(target)
            host = parts.netloc.lower()
            if not host or "duckduckgo.com" in host or host.removeprefix("www.") in _LOW_SIGNAL_HOSTS:
                continue
            if parts.path.lower().endswith(_SKIP_EXTENSIONS) and rewrite_arxiv_url(target) is None:
                continue
            if target not in seen_local:
                seen_local.add(target)
                hits.append(SearchHit(url=target, canonical_url=canonicalize_url(target)))
            if len(hits) >= limit:
                break
        if pageno == 1 and hits:
            self._put_cached_search_hits(query, hits, pageno=1)
        return hits

    def _search_urls(self, query: str, limit: int, *, pageno: int = 1) -> list[str]:
        return [h.url for h in self.search_hits(query, limit, pageno=pageno)]

    def search_and_read(self, query: str, limit: int = 2) -> list[dict[str, str]]:
        return list(self.iter_sources(query, limit))

    def fetch_page_detailed(self, url: str) -> FetchResult:
        """Fetch a page with SSRF checks, arXiv HTML rewrite, local HTML stripping, and negative caching."""
        canon = canonicalize_url(url) or url
        cached_item, cached_status = self._cache.get_page(canon)
        if cached_status == "ok" and cached_item is not None:
            return FetchResult(
                url=str(cached_item.get("url") or url),
                canonical_url=canon,
                status="cached",
                http_code=200,
                publisher=str(cached_item.get("publisher") or ""),
                title=str(cached_item.get("title") or ""),
                body=str(cached_item.get("passage") or ""),
                tables=tuple(cached_item.get("tables") or ()),
                date=str(cached_item.get("date") or ""),
                stripped_text=str(cached_item.get("stripped_text") or cached_item.get("passage") or ""),
            )
        if cached_status is not None:
            return FetchResult(url=url, canonical_url=canon, status=cached_status)

        targets = [url]
        arxiv_rewrites = rewrite_arxiv_url(url)
        if arxiv_rewrites is not None:
            targets = [arxiv_rewrites[0], arxiv_rewrites[1]]

        last_status = "error"
        last_code = 0
        last_error = ""
        for target_url in targets:
            try:
                html = self._call_get(target_url)
            except ValueError as exc:
                # SSRF / invalid scheme
                return FetchResult(url=url, canonical_url=canon, status="ssrf_blocked", error=str(exc))
            except urllib.error.HTTPError as exc:
                last_code = int(exc.code)
                last_error = str(exc)
                if exc.code in (401, 403, 429):
                    last_status = "blocked"
                elif exc.code == 404:
                    last_status = "empty"
                else:
                    last_status = "error"
                continue
            except TimeoutError as exc:
                last_status = "timeout"
                last_error = str(exc)
                continue
            except Exception as exc:
                msg = str(exc).lower()
                last_status = "timeout" if "timed out" in msg or "timeout" in msg else "error"
                last_error = str(exc)
                continue

            if not html or not html.strip():
                last_status = "empty"
                continue

            parser = _TextExtractor()
            parser.feed(html)
            body = parser.body_text()
            if not body.strip():
                last_status = "empty"
                continue
            title, pub_date, stripped_text, tables, paywall = strip_html_for_llm(html, target_url)
            if paywall and is_paywall_or_empty(body):
                last_status = "paywall"
                continue

            publisher = urlsplit(target_url).netloc.removeprefix("www.")
            if not pub_date:
                pub_date = _extract_pub_date(parser, html, target_url)
            item = {
                "url": url,
                "canonical_url": canon,
                "publisher": publisher,
                "title": parser.title.strip() or title,
                "passage": body,
                "stripped_text": stripped_text or body[:8_000],
                "tables": list(tables),
                "date": pub_date,
                "authority_tier": host_authority_tier(url),
            }
            self._cache.put_page(canon, item, status="ok", http_code=200)
            self._cache.record_domain_outcome(url, "ok")
            return FetchResult(
                url=url,
                canonical_url=canon,
                status="ok",
                http_code=200,
                publisher=item["publisher"],
                title=item["title"],
                body=body,
                tables=tables,
                date=pub_date,
                stripped_text=item["stripped_text"],
            )

        if last_status in ("blocked", "paywall", "timeout", "empty"):
            self._cache.put_page(canon, None, status=last_status, http_code=last_code)
            self._cache.record_domain_outcome(url, last_status)
        return FetchResult(
            url=url,
            canonical_url=canon,
            status=last_status,
            http_code=last_code,
            error=last_error,
        )

    def fetch_page(self, url: str) -> dict[str, Any] | None:
        res = self.fetch_page_detailed(url)
        if res.status not in ("ok", "cached") or not res.body.strip():
            return None
        return {
            "url": res.url,
            "canonical_url": res.canonical_url,
            "publisher": res.publisher,
            "title": res.title,
            "passage": res.body,
            "stripped_text": res.stripped_text,
            "tables": list(res.tables),
            "date": res.date,
            "status": res.status,
        }

    def fetch_urls_parallel(
        self,
        urls: Sequence[str],
        *,
        max_workers: int = 8,
        per_host_limit: int = 2,
        wave_deadline: float = 12.0,
        stop_event: Any = None,
        on_read: Callable[[str], None] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Fetch many URLs concurrently with per-host throttling, main-thread callbacks, and a hard wave deadline."""
        unique_urls = list(dict.fromkeys(u for u in urls if u))
        if not unique_urls:
            return {}
        host_locks: dict[str, threading.Semaphore] = {}
        map_lock = threading.Lock()

        def _fetch_one(target: str) -> tuple[str, dict[str, Any] | None]:
            if stop_event is not None and stop_event.is_set():
                return target, None
            host = urlsplit(target).netloc.lower()
            with map_lock:
                sem = host_locks.get(host)
                if sem is None:
                    sem = threading.Semaphore(max(1, per_host_limit))
                    host_locks[host] = sem
            with sem:
                if stop_event is not None and stop_event.is_set():
                    return target, None
                return target, self.fetch_page(target)

        fetched: dict[str, dict[str, Any]] = {}
        workers = max(1, min(max_workers, len(unique_urls)))
        pool = ThreadPoolExecutor(max_workers=workers)
        deadline = time.monotonic() + max(1.0, wave_deadline)
        try:
            futures = {pool.submit(_fetch_one, u): u for u in unique_urls}
            remaining_timeout = max(0.1, deadline - time.monotonic())
            for fut in as_completed(futures, timeout=remaining_timeout):
                if stop_event is not None and stop_event.is_set():
                    break
                url_key = futures[fut]
                if on_read:
                    on_read(url_key)
                try:
                    url, item = fut.result()
                    if item is not None:
                        fetched[url] = item
                except Exception:
                    continue
        except TimeoutError:
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return fetched

    def iter_sources(self, query: str, limit: int = 2, *, on_read=None, on_hits=None) -> Iterator[dict[str, Any]]:
        yielded = 0
        hits = self.search_hits(query, limit=max(limit * 5, 10))
        if on_hits:
            on_hits(hits, note=self.search_note(query) if not hits else "")
        for hit in hits:
            url = hit.url
            if yielded >= limit:
                break
            if on_read:
                on_read(url)
            item = self.fetch_page(url)
            if item is None:
                continue
            yield item
            yielded += 1
