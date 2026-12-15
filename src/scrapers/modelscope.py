"""ModelScope (魔搭社区) datasets scraper.

ModelScope is China's leading model and dataset hub, operated by Alibaba DAMO Academy.
It is the Chinese equivalent of Hugging Face and a critical source for tracking
Chinese AI labs' dataset releases.

API docs: https://modelscope.cn/docs/ModelScope%20Hub%E4%BD%BF%E7%94%A8%E6%96%87%E6%A1%A3
"""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import requests

from .base import BaseScraper
from .registry import register_scraper

from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger(__name__)

_NOISY_TAG_DOMAINS = frozenset({"extra_gated_heading", "pretty_name", "license", "language"})


@register_scraper("modelscope")
class ModelScopeScraper(BaseScraper):
    """Scraper for ModelScope Hub datasets.

    Monitors dataset releases on modelscope.cn, particularly from
    Chinese AI labs (Qwen, DeepSeek, Zhipu, BAAI, etc.).
    """

    name = "modelscope"
    source_type = "dataset_registry"

    DATASETS_API = "https://modelscope.cn/api/v1/datasets"
    MODELS_API = "https://modelscope.cn/api/v1/models"

    def __init__(self, config: dict = None, limit: int = 50, http_client: AsyncHTTPClient = None):
        super().__init__(config)
        self.limit = limit
        self._http = http_client
        self.headers = {
            "User-Agent": "AI-Dataset-Radar/1.0",
            "Accept": "application/json",
        }

    def _resolve_watch_orgs(self, config: dict = None, watch_orgs: list[str] | None = None) -> list[str]:
        if watch_orgs is not None:
            return [str(o).strip() for o in watch_orgs if str(o).strip()]
        cfg = config or self.config or {}
        if isinstance(cfg, dict) and "sources" in cfg:
            ms_cfg = (cfg.get("sources") or {}).get("modelscope") or {}
            orgs = ms_cfg.get("watch_orgs", [])
        else:
            orgs = cfg.get("watch_orgs", []) if isinstance(cfg, dict) else []
        return [str(o).strip() for o in (orgs or []) if str(o).strip()]

    @staticmethod
    def _extract_items(data: Any) -> list[dict]:
        """Extract dataset items from both current list-shaped Data and legacy nested dicts."""
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if not isinstance(data, dict):
            return []

        payload = data.get("Data")
        if isinstance(payload, list):
            return [item for item in payload if isinstance(item, dict)]
        if isinstance(payload, dict):
            nested = payload.get("Datasets") or payload.get("datasets") or []
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]

        lower_payload = data.get("data")
        if isinstance(lower_payload, list):
            return [item for item in lower_payload if isinstance(item, dict)]
        if isinstance(lower_payload, dict):
            nested = lower_payload.get("datasets") or lower_payload.get("Datasets") or []
            if isinstance(nested, list):
                return [item for item in nested if isinstance(item, dict)]

        return []

    @staticmethod
    def _parse_timestamp(value: Any) -> Optional[datetime]:
        """Parse ModelScope timestamps (Unix epoch seconds/ms or ISO-8601 strings)."""
        if value is None or value == "":
            return None
        if isinstance(value, (int, float)):
            if value <= 0:
                return None
            ts = float(value)
            if ts > 1e12:
                ts /= 1000.0
            try:
                return datetime.fromtimestamp(ts, tz=timezone.utc)
            except (OSError, OverflowError, ValueError):
                return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.isdigit():
                return ModelScopeScraper._parse_timestamp(int(text))
            try:
                dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except ValueError:
                return None
        return None

    @staticmethod
    def _normalize_tags(raw_tags: Any) -> list[str]:
        """Normalize ModelScope Tags (list[str] or current API list[dict]) to clean strings."""
        if not isinstance(raw_tags, list):
            return []
        tags: list[str] = []
        seen: set[str] = set()
        for item in raw_tags:
            if isinstance(item, str):
                val = item.strip()
                if val and val not in seen:
                    seen.add(val)
                    tags.append(val)
            elif isinstance(item, dict):
                domain = str(item.get("domain") or "").strip().lower()
                if domain in _NOISY_TAG_DOMAINS:
                    continue
                for key in ("task", "level1Tag", "label", "tag"):
                    val = str(item.get(key) or "").strip()
                    if val and val not in seen:
                        seen.add(val)
                        tags.append(val)
                        break
        return tags

    def _filter_by_days(self, items: list[dict], days: int | None) -> list[dict]:
        """Optionally filter parsed items by lookback window and annotate activity_type."""
        if days is None:
            return items
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, int(days)))
        kept: list[dict] = []
        for item in items:
            created_dt = self._parse_timestamp(item.get("created_at"))
            modified_dt = self._parse_timestamp(item.get("last_modified"))
            effective_dt = modified_dt or created_dt
            if created_dt and modified_dt and created_dt > modified_dt:
                effective_dt = created_dt
            if effective_dt is not None and effective_dt < cutoff:
                continue
            if created_dt is not None:
                item["activity_type"] = "new" if created_dt >= cutoff else "updated"
            elif modified_dt is not None:
                item["activity_type"] = "updated"
            kept.append(item)
        return kept

    def scrape(self, config: dict = None, days: int | None = None) -> list[dict]:
        """Scrape datasets from ModelScope Hub (synchronous).

        Args:
            config: Optional runtime configuration with 'watch_orgs' list.
            days: Optional lookback window in days.

        Returns:
            List of dataset dictionaries.
        """
        watch_orgs = self._resolve_watch_orgs(config=config)

        if watch_orgs:
            results = self._fetch_org_datasets(watch_orgs)
        else:
            results = self._fetch_recent()
        return self._filter_by_days(results, days)

    async def fetch(
        self,
        days: int | None = None,
        watch_orgs: list[str] | None = None,
    ) -> list[dict]:
        """Async fetch for main_intel.py pipeline integration."""
        orgs = self._resolve_watch_orgs(watch_orgs=watch_orgs)
        if not orgs:
            return await asyncio.to_thread(self.scrape, None, days)

        if self._http is None:
            return await asyncio.to_thread(self.scrape, {"watch_orgs": orgs}, days)

        sem = asyncio.Semaphore(5)

        async def _fetch_org(org: str) -> list[dict]:
            params = {
                "PageSize": 20,
                "PageNumber": 1,
                "SortBy": "GmtModified",
                "Owner": org,
            }
            async with sem:
                data = await self._http.get_json(
                    self.DATASETS_API,
                    params=params,
                    headers=self.headers,
                )
            if not data:
                return []
            parsed_items = []
            for ds in self._extract_items(data):
                parsed = self._parse_dataset(ds, org=org)
                if parsed:
                    parsed_items.append(parsed)
            return parsed_items

        org_results = await asyncio.gather(
            *[_fetch_org(org) for org in orgs],
            return_exceptions=True,
        )
        combined: list[dict] = []
        for org, res in zip(orgs, org_results):
            if isinstance(res, Exception):
                logger.info("Error fetching ModelScope datasets for %s: %s", org, res)
                continue
            combined.extend(res)

        deduped = self.deduplicate(combined)
        return self._filter_by_days(deduped, days)

    def _fetch_recent(self) -> list[dict]:
        """Fetch recently created datasets.

        Returns:
            List of dataset info dictionaries.
        """
        params = {
            "PageSize": self.limit,
            "PageNumber": 1,
            "SortBy": "GmtCreate",
        }

        try:
            response = requests.get(
                self.DATASETS_API,
                params=params,
                headers=self.headers,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
        except requests.RequestException as e:
            logger.info("Error fetching ModelScope datasets: %s", e)
            return []

        items = self._extract_items(data)

        results = []
        for ds in items:
            parsed = self._parse_dataset(ds)
            if parsed:
                results.append(parsed)

        return results

    def _fetch_org_datasets(self, orgs: list[str]) -> list[dict]:
        """Fetch datasets from specific organizations.

        Args:
            orgs: List of organization/user names on ModelScope.

        Returns:
            Combined list of dataset info dictionaries.
        """
        import time

        results = []
        for org in orgs:
            params = {
                "PageSize": 20,
                "PageNumber": 1,
                "SortBy": "GmtModified",
                "Owner": org,
            }

            try:
                response = requests.get(
                    self.DATASETS_API,
                    params=params,
                    headers=self.headers,
                    timeout=30,
                )
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as e:
                logger.info("Error fetching ModelScope datasets for %s: %s", org, e)
                continue

            items = self._extract_items(data)

            for ds in items:
                parsed = self._parse_dataset(ds, org=org)
                if parsed:
                    results.append(parsed)

            # Rate limiting
            time.sleep(0.5)

        return self.deduplicate(results)

    def _parse_dataset(self, ds: dict, org: str = "") -> Optional[dict]:
        """Parse a dataset entry from the API response.

        Args:
            ds: Raw dataset dictionary from API.
            org: Organization name override.

        Returns:
            Parsed dataset info or None if parsing fails.
        """
        try:
            dataset_name = str(ds.get("Name") or ds.get("name") or "").strip()
            if not dataset_name:
                return None
            owner = str(
                ds.get("Namespace") or ds.get("Owner") or ds.get("owner") or org or ""
            ).strip()
            dataset_id = f"{owner}/{dataset_name}" if owner else dataset_name

            created_at = self._parse_timestamp(
                ds.get("GmtCreate") if ds.get("GmtCreate") is not None else ds.get("gmt_create")
            )
            # ModelScope bumps GmtModified on background stat refreshes even for old repos;
            # prefer LastUpdatedTime (actual content update) when available.
            raw_modified = ds.get("LastUpdatedTime")
            if raw_modified is None or raw_modified == "":
                raw_modified = ds.get("last_updated_time")
            if raw_modified is None or raw_modified == "":
                raw_modified = ds.get("GmtModified")
            if raw_modified is None or raw_modified == "":
                raw_modified = ds.get("gmt_modified")
            last_modified = self._parse_timestamp(raw_modified)

            description = (
                ds.get("ChineseDescription")
                or ds.get("Description")
                or ds.get("description")
                or ds.get("ChineseName")
                or ""
            )
            readme_content = ds.get("ReadmeContent") or ""
            dataset_url = f"https://modelscope.cn/datasets/{dataset_id}"

            result = {
                "source": "modelscope",
                "id": dataset_id,
                "name": dataset_name,
                "author": owner,
                "downloads": ds.get("Downloads", ds.get("downloads", 0)) or 0,
                "likes": ds.get("Likes", ds.get("likes", 0)) or 0,
                "tags": self._normalize_tags(ds.get("Tags", ds.get("tags", []))),
                "description": str(description).strip(),
                "license": ds.get("License") or ds.get("license") or "",
                "created_at": created_at.isoformat() if created_at else None,
                "last_modified": last_modified.isoformat() if last_modified else None,
                "url": dataset_url,
                "source_url": dataset_url,
            }
            if isinstance(readme_content, str) and readme_content.strip():
                result["card_data"] = readme_content.strip()[:5000]
            return result
        except Exception as e:
            logger.info("Error parsing ModelScope dataset %s: %s", ds.get("Name", "unknown"), e)
            return None
