from __future__ import annotations

"""Organization tracker for monitoring specific orgs on HuggingFace.

Tracks AI Labs and data vendors by fetching their datasets and models
from HuggingFace API.
"""

import asyncio
from datetime import datetime, timedelta
from typing import Optional

from utils.logging_config import get_logger
from utils.cache import get_cache
from utils.async_http import AsyncHTTPClient, AsyncRateLimiter

logger = get_logger(__name__)


class OrgTracker:
    """Track specific organizations on HuggingFace.

    Monitors:
    - AI Labs (OpenAI, Anthropic, Meta, etc.)
    - Data vendors (Scale AI, Surge AI, etc.)
    """

    HF_API_URL = "https://huggingface.co/api"

    def __init__(self, config: dict, http_client: AsyncHTTPClient = None):
        """Initialize the organization tracker.

        Args:
            config: Configuration dict with watched_orgs and watched_vendors.
            http_client: Optional shared AsyncHTTPClient instance.
        """
        self.config = config
        self._http = http_client or AsyncHTTPClient(
            headers={"User-Agent": "AI-Dataset-Radar/4.0"},
        )

        # Parse watched organizations
        self.watched_orgs = self._parse_orgs(config.get("watched_orgs", {}))
        self.watched_vendors = self._parse_vendors(config.get("watched_vendors", {}))

        # Async rate limiting (cooperative, no lock needed)
        self._rate_limiter = AsyncRateLimiter(calls_per_second=10)
        self._cache = get_cache()

    def _parse_orgs(self, orgs_config: dict) -> dict:
        """Parse organization configuration into flat structure.

        Args:
            orgs_config: Nested org config from YAML.

        Returns:
            Flat dict: org_name -> {hf_ids, keywords, category, priority}
        """
        result = {}
        for category, orgs in orgs_config.items():
            if not isinstance(orgs, dict):
                continue
            for org_name, org_info in orgs.items():
                if not isinstance(org_info, dict):
                    continue
                result[org_name] = {
                    "hf_ids": org_info.get("hf_ids", []),
                    "keywords": org_info.get("keywords", []),
                    "category": category,
                    "priority": org_info.get("priority", "medium"),
                }
        return result

    def _parse_vendors(self, vendors_config: dict) -> dict:
        """Parse vendor configuration into flat structure."""
        result = {}
        for tier, vendors in vendors_config.items():
            if not isinstance(vendors, dict):
                continue
            for vendor_name, vendor_info in vendors.items():
                if not isinstance(vendor_info, dict):
                    continue
                result[vendor_name] = {
                    "hf_ids": vendor_info.get("hf_ids", []),
                    "github": vendor_info.get("github", []),
                    "keywords": vendor_info.get("keywords", []),
                    "tier": tier,
                    "blog_url": vendor_info.get("blog_url"),
                }
        return result

    async def _rate_limit(self):
        """Apply cooperative async rate limiting between requests."""
        await self._rate_limiter.acquire()

    def _parse_timestamp(self, value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)
        except ValueError:
            return None

    def _populate_item_timestamps(self, item: dict, cutoff: datetime) -> None:
        """Normalize created_at / last_modified and distinguish new vs updated items."""
        created = item.get("createdAt") or item.get("created_at") or ""
        modified = item.get("lastModified") or item.get("last_modified") or ""
        item["created_at"] = created
        item["last_modified"] = modified
        created_dt = self._parse_timestamp(created)
        if created_dt is not None:
            item["activity_type"] = "new" if created_dt >= cutoff else "updated"
        elif modified:
            item["activity_type"] = "updated"

    async def _request_with_retry(
        self, url: str, params: dict, cache_key: str, description: str, max_retries: int = 3
    ) -> list[dict]:
        """Make an HF API request with retry and cache fallback.

        Args:
            url: API endpoint URL.
            params: Query parameters.
            cache_key: Cache key for storing/retrieving results.
            description: Description for logging.
            max_retries: Maximum retry attempts.

        Returns:
            List of result dictionaries.
        """
        # Synchronous cache check (FileCache is sync)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        await self._rate_limit()

        result = await self._http.get_json(url, params=params, max_retries=max_retries)
        if result is not None:
            # Synchronous cache set (FileCache is sync)
            self._cache.set(cache_key, result, ttl=3600)
            return result

        logger.warning("All retries failed for %s", description)
        return []

    async def _fetch_org_datasets(self, org_id: str, limit: int = 100) -> list[dict]:
        """Fetch datasets from a specific organization (with caching + retry).

        Args:
            org_id: HuggingFace organization ID.
            limit: Maximum datasets to fetch.

        Returns:
            List of dataset dictionaries.
        """
        return await self._request_with_retry(
            url=f"{self.HF_API_URL}/datasets",
            params={
                "author": org_id,
                "limit": limit,
                "sort": "lastModified",
                "direction": -1,
                "full": "true",
            },
            cache_key=f"hf:datasets:{org_id}:{limit}",
            description=f"datasets/{org_id}",
        )

    async def _fetch_org_models(self, org_id: str, limit: int = 50) -> list[dict]:
        """Fetch models from a specific organization (with caching + retry).

        Args:
            org_id: HuggingFace organization ID.
            limit: Maximum models to fetch.

        Returns:
            List of model dictionaries.
        """
        return await self._request_with_retry(
            url=f"{self.HF_API_URL}/models",
            params={
                "author": org_id,
                "limit": limit,
                "sort": "lastModified",
                "direction": -1,
                "full": "true",
            },
            cache_key=f"hf:models:{org_id}:{limit}",
            description=f"models/{org_id}",
        )

    async def _fetch_single_org(
        self,
        org_name: str,
        org_info: dict,
        cutoff: datetime,
        min_timestamp: str | None = None,
    ) -> Optional[tuple]:
        """Fetch datasets and models for a single org.

        Args:
            org_name: Organization name.
            org_info: Organization config info.
            cutoff: Cutoff datetime for recency filtering.

        Returns:
            Tuple of (category, org_name, org_data) or None.
        """
        category = org_info["category"]
        org_data = {
            "datasets": [],
            "models": [],
            "priority": org_info["priority"],
        }

        # Fetch all datasets + models for all hf_ids in parallel
        fetch_tasks = []
        hf_id_list = []
        for hf_id in org_info["hf_ids"]:
            fetch_tasks.append(self._fetch_org_datasets(hf_id))
            fetch_tasks.append(self._fetch_org_models(hf_id))
            hf_id_list.append(hf_id)

        fetch_results = await asyncio.gather(*fetch_tasks, return_exceptions=True)
        min_dt = self._parse_timestamp(min_timestamp)
        seen_ds_ids: set[str] = set()
        seen_model_ids: set[str] = set()

        for i, hf_id in enumerate(hf_id_list):
            ds_result = fetch_results[i * 2]
            model_result = fetch_results[i * 2 + 1]

            datasets = ds_result if not isinstance(ds_result, Exception) else []
            for ds in datasets:
                ds_id = ds.get("id")
                if ds_id and ds_id in seen_ds_ids:
                    continue
                ds["_org"] = org_name
                ds["_hf_id"] = hf_id
                self._populate_item_timestamps(ds, cutoff)
                modified = ds["last_modified"]
                if modified:
                    try:
                        mod_date = datetime.fromisoformat(modified.replace("Z", "+00:00"))
                        mod_naive = mod_date.replace(tzinfo=None)
                        if min_dt and mod_naive <= min_dt:
                            break
                        if mod_naive >= cutoff:
                            org_data["datasets"].append(ds)
                            if ds_id:
                                seen_ds_ids.add(ds_id)
                        else:
                            break
                    except (ValueError, TypeError):
                        org_data["datasets"].append(ds)
                        if ds_id:
                            seen_ds_ids.add(ds_id)
                else:
                    org_data["datasets"].append(ds)
                    if ds_id:
                        seen_ds_ids.add(ds_id)

            models = model_result if not isinstance(model_result, Exception) else []
            for model in models:
                model_id = model.get("id")
                if model_id and model_id in seen_model_ids:
                    continue
                model["_org"] = org_name
                model["_hf_id"] = hf_id
                self._populate_item_timestamps(model, cutoff)
                modified = model["last_modified"]
                if modified:
                    try:
                        mod_date = datetime.fromisoformat(modified.replace("Z", "+00:00"))
                        mod_naive = mod_date.replace(tzinfo=None)
                        if min_dt and mod_naive <= min_dt:
                            break
                        if mod_naive >= cutoff:
                            org_data["models"].append(model)
                            if model_id:
                                seen_model_ids.add(model_id)
                        else:
                            break
                    except (ValueError, TypeError):
                        org_data["models"].append(model)
                        if model_id:
                            seen_model_ids.add(model_id)

        if org_data["datasets"] or org_data["models"]:
            return (category, org_name, org_data)
        return None

    async def fetch_lab_activity(
        self,
        days: int = 7,
        org_watermarks: dict[str, str] | None = None,
    ) -> dict:
        """Fetch recent activity from all watched AI labs (concurrent with semaphore).

        Args:
            days: Look back period in days.

        Returns:
            Dict organized by category -> org -> {datasets, models}
        """
        cutoff = datetime.now() - timedelta(days=days)
        results = {
            "frontier_labs": {},
            "emerging_labs": {},
            "research_labs": {},
        }

        total_orgs = len(self.watched_orgs)
        logger.info("  Tracking %s AI labs...", total_orgs)

        sem = asyncio.Semaphore(10)

        async def _bounded(name, info):
            async with sem:
                min_ts = org_watermarks.get(name) if org_watermarks else None
                return await self._fetch_single_org(
                    name, info, cutoff, min_timestamp=min_ts
                )

        tasks = [_bounded(name, info) for name, info in self.watched_orgs.items()]
        results_raw = await asyncio.gather(*tasks, return_exceptions=True)

        done_count = 0
        for name, result in zip(self.watched_orgs.keys(), results_raw):
            done_count += 1
            if isinstance(result, Exception):
                logger.warning("Error fetching org %s: %s", name, result)
                continue
            if result:
                category, org_name, org_data = result
                if category not in results:
                    results[category] = {}
                results[category][org_name] = org_data
            if done_count % 10 == 0:
                logger.info("    Processed %s/%s orgs...", done_count, total_orgs)

        return results

    async def fetch_vendor_activity(
        self,
        days: int = 7,
        org_watermarks: dict[str, str] | None = None,
    ) -> dict:
        """Fetch recent activity from watched data vendors (concurrent with semaphore).

        Args:
            days: Look back period in days.

        Returns:
            Dict organized by tier -> vendor -> {datasets, repos}
        """
        cutoff = datetime.now() - timedelta(days=days)
        results = {
            "premium": {},
            "specialized": {},
        }

        total_vendors = len(self.watched_vendors)
        logger.info("  Tracking %s data vendors...", total_vendors)

        sem = asyncio.Semaphore(10)

        async def _fetch_vendor(vendor_name, vendor_info):
            async with sem:
                vendor_data = {
                    "datasets": [],
                    "blog_url": vendor_info.get("blog_url"),
                }
                min_ts = org_watermarks.get(vendor_name) if org_watermarks else None
                min_dt = self._parse_timestamp(min_ts) if min_ts else None
                seen_vendor_ds: set[str] = set()
                for hf_id in vendor_info["hf_ids"]:
                    datasets = await self._fetch_org_datasets(hf_id)
                    for ds in datasets:
                        ds_id = ds.get("id")
                        if ds_id and ds_id in seen_vendor_ds:
                            continue
                        ds["_vendor"] = vendor_name
                        ds["_hf_id"] = hf_id
                        self._populate_item_timestamps(ds, cutoff)
                        modified = ds["last_modified"]
                        if modified:
                            try:
                                mod_date = datetime.fromisoformat(modified.replace("Z", "+00:00"))
                                mod_naive = mod_date.replace(tzinfo=None)
                                if min_dt and mod_naive <= min_dt:
                                    break
                                if mod_naive >= cutoff:
                                    vendor_data["datasets"].append(ds)
                                    if ds_id:
                                        seen_vendor_ds.add(ds_id)
                            except (ValueError, TypeError):
                                vendor_data["datasets"].append(ds)
                                if ds_id:
                                    seen_vendor_ds.add(ds_id)
                return vendor_info["tier"], vendor_name, vendor_data

        tasks = [
            _fetch_vendor(name, info)
            for name, info in self.watched_vendors.items()
        ]
        results_raw = await asyncio.gather(*tasks, return_exceptions=True)

        for result in results_raw:
            if isinstance(result, Exception):
                logger.warning("Error fetching vendor: %s", result)
                continue
            tier, vendor_name, vendor_data = result
            if vendor_data["datasets"]:
                if tier not in results:
                    results[tier] = {}
                results[tier][vendor_name] = vendor_data

        return results

    async def fetch_all(self, days: int = 7) -> dict:
        """Fetch all tracked activity.

        Args:
            days: Look back period in days.

        Returns:
            Combined results for labs and vendors.
        """
        logger.info("Fetching AI lab activity...")
        labs = await self.fetch_lab_activity(days)

        logger.info("Fetching vendor activity...")
        vendors = await self.fetch_vendor_activity(days)

        # Count items
        lab_datasets = sum(
            len(org_data["datasets"])
            for category in labs.values()
            for org_data in category.values()
        )
        lab_models = sum(
            len(org_data["models"]) for category in labs.values() for org_data in category.values()
        )
        vendor_datasets = sum(
            len(vendor_data["datasets"])
            for tier in vendors.values()
            for vendor_data in tier.values()
        )

        logger.info("  Labs: %s datasets, %s models", lab_datasets, lab_models)
        logger.info("  Vendors: %s datasets", vendor_datasets)

        return {
            "labs": labs,
            "vendors": vendors,
            "summary": {
                "lab_datasets": lab_datasets,
                "lab_models": lab_models,
                "vendor_datasets": vendor_datasets,
                "period_days": days,
            },
        }

    def get_all_hf_ids(self) -> list[str]:
        """Get all HuggingFace IDs being tracked.

        Returns:
            List of all org/vendor HF IDs.
        """
        ids = []
        for org_info in self.watched_orgs.values():
            ids.extend(org_info["hf_ids"])
        for vendor_info in self.watched_vendors.values():
            ids.extend(vendor_info["hf_ids"])
        return list(set(ids))
