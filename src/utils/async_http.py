"""Async HTTP utilities with connection pooling, conditional ETag/Last-Modified caching, retry, and rate limiting."""

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Optional
import zlib

import aiohttp

from utils.logging_config import get_logger

logger = get_logger("async_http")

# Default timeout configuration
DEFAULT_TIMEOUT = aiohttp.ClientTimeout(total=20, connect=5, sock_read=12)

# Retry configuration: 1 initial attempt + up to 4 exponential-backoff retries (1s / 2s / 4s / 8s + jitter)
DEFAULT_RETRIES = 5
DEFAULT_BACKOFF_FACTOR = 1.0
DEFAULT_JITTER_RATIO = 0.2
RETRY_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_RETRY_AFTER_SECONDS = 120.0


def _parse_retry_after(raw_value: Optional[str]) -> Optional[float]:
    """Parse an HTTP Retry-After header (seconds or HTTP-date) capped at MAX_RETRY_AFTER_SECONDS."""
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        secs = float(text)
        return max(0.0, min(secs, MAX_RETRY_AFTER_SECONDS))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, min(delta, MAX_RETRY_AFTER_SECONDS))
    except (TypeError, ValueError, OverflowError):
        return None


def _compute_backoff(
    attempt: int,
    backoff_factor: float,
    *,
    jitter_ratio: float = DEFAULT_JITTER_RATIO,
) -> float:
    """Compute exponential backoff (backoff_factor * 2**attempt) with bounded positive jitter."""
    if backoff_factor <= 0.0:
        return 0.0
    base = backoff_factor * (2 ** attempt)
    jitter = random.uniform(0.0, base * max(0.0, jitter_ratio)) if jitter_ratio > 0.0 else 0.0
    return base + jitter


class ConditionalHTTPCache:
    """Lightweight disk cache storing ETag / Last-Modified validators & gzip-compressed response bodies."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.index_path = self.cache_dir / "index.json"
        self.bodies_dir = self.cache_dir / "bodies"
        self._index: dict[str, dict[str, str]] = {}
        self._loaded = False

    @staticmethod
    def _cache_key(url: str, params: Optional[dict] = None) -> str:
        if params:
            canon = f"{url}?{json.dumps(params, sort_keys=True, ensure_ascii=False)}"
        else:
            canon = url
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self.index_path.is_file():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._index = {
                        str(k): dict(v)
                        for k, v in raw.items()
                        if isinstance(v, dict)
                    }
            except (OSError, json.JSONDecodeError):
                self._index = {}

    def _save_index(self) -> None:
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = self.index_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(self._index, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_path.replace(self.index_path)
        except OSError as exc:
            logger.warning("Failed to persist HTTP conditional cache index: %s", exc)

    def get_validators(self, url: str, params: Optional[dict] = None) -> dict[str, str]:
        """Return conditional request headers if a valid cached body exists for ``url``."""
        self._ensure_loaded()
        key = self._cache_key(url, params)
        entry = self._index.get(key)
        if not entry:
            return {}
        body_path = self.bodies_dir / f"{key}.gz"
        if not body_path.is_file():
            return {}
        headers: dict[str, str] = {}
        if entry.get("etag"):
            headers["If-None-Match"] = entry["etag"]
        if entry.get("last_modified"):
            headers["If-Modified-Since"] = entry["last_modified"]
        return headers

    def read_body(self, url: str, params: Optional[dict] = None) -> Optional[bytes]:
        """Read cached response body bytes for ``url`` (used on HTTP 304 Not Modified)."""
        self._ensure_loaded()
        key = self._cache_key(url, params)
        body_path = self.bodies_dir / f"{key}.gz"
        if not body_path.is_file():
            return None
        try:
            return gzip.decompress(body_path.read_bytes())
        except (OSError, EOFError, zlib.error) as exc:
            logger.warning("Failed reading cached HTTP body for %s: %s", url, exc)
            return None

    def store(
        self,
        url: str,
        body: bytes,
        *,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        params: Optional[dict] = None,
    ) -> None:
        """Persist response body & ETag/Last-Modified validators when at least one validator is present."""
        etag_clean = str(etag or "").strip()
        lm_clean = str(last_modified or "").strip()
        if not etag_clean and not lm_clean:
            return
        self._ensure_loaded()
        key = self._cache_key(url, params)
        try:
            self.bodies_dir.mkdir(parents=True, exist_ok=True)
            body_path = self.bodies_dir / f"{key}.gz"
            tmp_body = body_path.with_suffix(".gz.tmp")
            tmp_body.write_bytes(gzip.compress(body, compresslevel=6))
            tmp_body.replace(body_path)
        except OSError as exc:
            logger.warning("Failed writing cached HTTP body for %s: %s", url, exc)
            return

        self._index[key] = {
            "url": url,
            "etag": etag_clean,
            "last_modified": lm_clean,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_index()


class AsyncRateLimiter:
    """Cooperative rate limiter for asyncio with lock to prevent race conditions."""

    def __init__(self, calls_per_second: float = 10.0):
        self._min_interval = 1.0 / calls_per_second
        self._last_call = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self):
        async with self._lock:
            loop = asyncio.get_running_loop()
            now = loop.time()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                await asyncio.sleep(self._min_interval - elapsed)
            self._last_call = asyncio.get_running_loop().time()


class AsyncHTTPClient:
    """Shared async HTTP client with connection pooling, conditional ETag/Last-Modified caching, and retry."""

    def __init__(
        self,
        concurrency_limit: int = 30,
        per_host_limit: int = 10,
        timeout: aiohttp.ClientTimeout = None,
        headers: dict = None,
        cache_dir: Optional[Path] = None,
    ):
        self._concurrency_limit = concurrency_limit
        self._per_host_limit = per_host_limit
        self._timeout = timeout or DEFAULT_TIMEOUT
        self._headers = headers or {"User-Agent": "AI-Dataset-Radar/6.0"}
        self._session: Optional[aiohttp.ClientSession] = None
        self._cache: Optional[ConditionalHTTPCache] = (
            ConditionalHTTPCache(Path(cache_dir)) if cache_dir is not None else None
        )

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit=self._concurrency_limit,
                limit_per_host=self._per_host_limit,
            )
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                connector=connector,
                headers=self._headers,
            )
        return self._session

    async def get(
        self,
        url: str,
        headers: dict = None,
        params: dict = None,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        timeout: Optional[aiohttp.ClientTimeout] = None,
        use_cache: bool = True,
        jitter_ratio: float = DEFAULT_JITTER_RATIO,
    ) -> Optional[bytes]:
        """Async GET with conditional ETag/Last-Modified caching and exponential backoff retry."""
        session = await self._get_session()
        merged_headers = dict(headers) if headers else {}
        cond_headers: dict[str, str] = {}
        if use_cache and self._cache is not None:
            cond_headers = self._cache.get_validators(url, params=params)
            for hk, hv in cond_headers.items():
                if hk not in merged_headers:
                    merged_headers[hk] = hv

        req_kwargs: dict[str, Any] = {
            "headers": merged_headers if merged_headers else None,
            "params": params,
        }
        if timeout is not None:
            req_kwargs["timeout"] = timeout

        for attempt in range(max_retries):
            has_next = attempt < max_retries - 1
            try:
                async with session.get(url, **req_kwargs) as resp:
                    if resp.status == 200:
                        body = await resp.read()
                        if use_cache and self._cache is not None:
                            self._cache.store(
                                url,
                                body,
                                etag=resp.headers.get("ETag"),
                                last_modified=resp.headers.get("Last-Modified"),
                                params=params,
                            )
                        return body
                    elif resp.status == 304:
                        if use_cache and self._cache is not None:
                            cached_body = self._cache.read_body(url, params=params)
                            if cached_body is not None:
                                logger.debug("HTTP 304 Not Modified cache hit for %s", url)
                                return cached_body
                        # Cached file vanished mid-flight; retry once without conditional headers
                        if has_next and cond_headers:
                            for hk in cond_headers:
                                merged_headers.pop(hk, None)
                            req_kwargs["headers"] = merged_headers if merged_headers else None
                            continue
                        return None
                    elif resp.status == 429:
                        ra_parsed = _parse_retry_after(resp.headers.get("Retry-After"))
                        wait = ra_parsed if ra_parsed is not None else 60.0
                        if has_next:
                            logger.warning("Rate limited (429) on %s, waiting %.1fs", url, wait)
                            await asyncio.sleep(wait)
                        else:
                            logger.error("Rate limited (429) exhausted retries for %s", url)
                    elif resp.status in RETRY_STATUS_CODES:
                        ra_parsed = _parse_retry_after(resp.headers.get("Retry-After"))
                        wait = (
                            ra_parsed
                            if ra_parsed is not None
                            else _compute_backoff(
                                attempt, backoff_factor, jitter_ratio=jitter_ratio
                            )
                        )
                        if has_next:
                            logger.warning(
                                "Server error %d for %s, retry %d/%d in %.2fs",
                                resp.status,
                                url,
                                attempt + 1,
                                max_retries - 1,
                                wait,
                            )
                            await asyncio.sleep(wait)
                        else:
                            logger.error("Server error %d exhausted retries for %s", resp.status, url)
                    elif resp.status == 403:
                        logger.warning("Forbidden (403) for %s", url)
                        return None
                    elif resp.status == 404:
                        return None
                    else:
                        logger.warning("HTTP %d for %s", resp.status, url)
                        return None
            except asyncio.TimeoutError:
                if has_next:
                    wait = _compute_backoff(attempt, backoff_factor, jitter_ratio=jitter_ratio)
                    logger.warning("Timeout for %s, retry in %.2fs", url, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.error("All retries timed out for %s", url)
                    return None
            except aiohttp.ClientError as e:
                if has_next:
                    wait = _compute_backoff(attempt, backoff_factor, jitter_ratio=jitter_ratio)
                    logger.warning("Request error for %s: %s, retry in %.2fs", url, e, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.error("All retries failed for %s: %s", url, e)
                    return None
        return None

    async def get_json(
        self,
        url: str,
        headers: dict = None,
        params: dict = None,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
    ) -> Optional[Any]:
        """Async GET and parse JSON response."""
        data = await self.get(
            url,
            headers=headers,
            params=params,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )
        if data is None:
            return None
        try:
            return json.loads(data)
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("JSON parse error for %s: %s", url, e)
            return None

    async def get_text(
        self,
        url: str,
        headers: dict = None,
        params: dict = None,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        encoding: str = "utf-8",
    ) -> Optional[str]:
        """Async GET and return response as text."""
        data = await self.get(
            url,
            headers=headers,
            params=params,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )
        if data is None:
            return None
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            return data.decode("utf-8", errors="replace")

    async def post(
        self,
        url: str,
        json_body: Optional[Any] = None,
        data: Optional[Any] = None,
        headers: dict = None,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        timeout: Optional[aiohttp.ClientTimeout] = None,
        jitter_ratio: float = DEFAULT_JITTER_RATIO,
    ) -> Optional[bytes]:
        """Async POST with retry and rate limit handling. Returns response body bytes."""
        session = await self._get_session()
        req_kwargs: dict[str, Any] = {"headers": headers}
        if json_body is not None:
            req_kwargs["json"] = json_body
        elif data is not None:
            req_kwargs["data"] = data
        if timeout is not None:
            req_kwargs["timeout"] = timeout
        for attempt in range(max_retries):
            has_next = attempt < max_retries - 1
            try:
                async with session.post(url, **req_kwargs) as resp:
                    if resp.status == 200:
                        return await resp.read()
                    elif resp.status == 429:
                        ra_parsed = _parse_retry_after(resp.headers.get("Retry-After"))
                        wait = ra_parsed if ra_parsed is not None else 60.0
                        if has_next:
                            logger.warning("Rate limited on POST %s, waiting %.1fs", url, wait)
                            await asyncio.sleep(wait)
                    elif resp.status in RETRY_STATUS_CODES:
                        ra_parsed = _parse_retry_after(resp.headers.get("Retry-After"))
                        wait = (
                            ra_parsed
                            if ra_parsed is not None
                            else _compute_backoff(
                                attempt, backoff_factor, jitter_ratio=jitter_ratio
                            )
                        )
                        if has_next:
                            logger.warning(
                                "Server error %d for POST %s, retry in %.2fs",
                                resp.status,
                                url,
                                wait,
                            )
                            await asyncio.sleep(wait)
                    elif resp.status in (403, 404):
                        logger.warning("HTTP %d for POST %s", resp.status, url)
                        return None
                    else:
                        logger.warning("HTTP %d for POST %s", resp.status, url)
                        return None
            except asyncio.TimeoutError:
                if has_next:
                    wait = _compute_backoff(attempt, backoff_factor, jitter_ratio=jitter_ratio)
                    logger.warning("Timeout for POST %s, retry in %.2fs", url, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.error("All retries timed out for POST %s", url)
                    return None
            except aiohttp.ClientError as e:
                if has_next:
                    wait = _compute_backoff(attempt, backoff_factor, jitter_ratio=jitter_ratio)
                    logger.warning("Request error for POST %s: %s, retry in %.2fs", url, e, wait)
                    await asyncio.sleep(wait)
                else:
                    logger.error("All retries failed for POST %s: %s", url, e)
                    return None
        return None

    async def post_json(
        self,
        url: str,
        json_body: Optional[Any] = None,
        headers: dict = None,
        max_retries: int = DEFAULT_RETRIES,
        backoff_factor: float = DEFAULT_BACKOFF_FACTOR,
        timeout: Optional[aiohttp.ClientTimeout] = None,
    ) -> Optional[Any]:
        """Async POST JSON and parse JSON response."""
        data = await self.post(
            url,
            json_body=json_body,
            headers=headers,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            timeout=timeout,
        )
        if data is None:
            return None
        try:
            return json.loads(data)
        except (json.JSONDecodeError, ValueError) as e:
            logger.error("JSON parse error for POST %s: %s", url, e)
            return None

    async def head(
        self,
        url: str,
        headers: dict = None,
        allow_redirects: bool = True,
        timeout: float = 5,
    ) -> Optional[int]:
        """Async HEAD request. Returns status code or None on failure."""
        session = await self._get_session()
        try:
            req_timeout = aiohttp.ClientTimeout(total=timeout)
            async with session.head(
                url, headers=headers, allow_redirects=allow_redirects, timeout=req_timeout
            ) as resp:
                return resp.status
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None

    async def close(self):
        """Close the underlying session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()
