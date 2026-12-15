"""arXiv papers scraper for RLHF and data annotation related papers.

Enhanced scraper with tighter search queries focused on:
- RLHF / preference learning
- Data annotation methodology
- Training data quality
"""

import feedparser
import urllib.parse
from datetime import datetime
from typing import Optional

from scan_window import arxiv_submitted_clause, parse_iso_date

from .base import BaseScraper
from .registry import register_scraper

from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger(__name__)


@register_scraper("arxiv")
class ArxivScraper(BaseScraper):
    """Scraper for arXiv papers related to RLHF and data annotation."""

    name = "arxiv"
    source_type = "paper"

    BASE_URL = "http://export.arxiv.org/api/query"

    # Search terms focused on RLHF and data annotation
    SEARCH_TERMS = [
        # RLHF related
        '"human feedback"',
        '"RLHF"',
        '"preference learning"',
        '"reward model"',
        # Data annotation
        '"data annotation"',
        '"annotation guideline"',
        '"crowdsourcing"',
        # Instruction tuning
        '"instruction tuning"',
        '"instruction following"',
        # Data quality
        '"data curation"',
        '"synthetic data"',
    ]

    def __init__(
        self, limit: int = 50, categories: Optional[list[str]] = None, config: dict = None,
        http_client: AsyncHTTPClient = None,
    ):
        """Initialize arXiv scraper.

        Args:
            limit: Maximum number of papers to fetch.
            categories: arXiv categories to search.
            config: Optional configuration dict.
            http_client: Optional shared AsyncHTTPClient instance.
        """
        super().__init__(config)
        self.limit = limit
        arxiv_cfg = {}
        if isinstance(config, dict):
            sources_cfg = config.get("sources")
            if isinstance(sources_cfg, dict) and isinstance(sources_cfg.get("arxiv"), dict):
                arxiv_cfg = sources_cfg["arxiv"]
            elif "categories" in config or "keywords" in config:
                arxiv_cfg = config

        configured_categories = arxiv_cfg.get("categories")
        if categories:
            self.categories = list(categories)
        elif isinstance(configured_categories, list) and configured_categories:
            self.categories = [str(c).strip() for c in configured_categories if str(c).strip()]
        else:
            self.categories = ["cs.CL", "cs.LG", "cs.AI"]

        configured_keywords = arxiv_cfg.get("keywords")
        if isinstance(configured_keywords, list) and configured_keywords:
            terms = []
            for kw in configured_keywords:
                text = str(kw).strip()
                if not text:
                    continue
                terms.append(text if (text.startswith('"') and text.endswith('"')) else f'"{text}"')
            self.search_terms = terms or list(self.SEARCH_TERMS)
        else:
            self.search_terms = list(self.SEARCH_TERMS)

        self._http = http_client or AsyncHTTPClient()

    async def scrape(self, config: dict = None) -> list[dict]:
        """Scrape papers from arXiv.

        Args:
            config: Optional runtime configuration.

        Returns:
            List of paper dictionaries.
        """
        return await self.fetch()

    async def fetch(self, submitted_from: str | None = None, submitted_until: str | None = None) -> list[dict]:
        """Fetch RLHF/annotation related papers from arXiv.

        Args:
            submitted_from: Inclusive YYYY-MM-DD when scanning a past window.
            submitted_until: Exclusive YYYY-MM-DD when scanning a past window.

        Returns:
            List of paper information dictionaries.
        """
        # Build search query
        cat_query = " OR ".join([f"cat:{cat}" for cat in self.categories])
        terms_query = " OR ".join([f"ti:{term} OR abs:{term}" for term in self.search_terms])
        query = f"({cat_query}) AND ({terms_query})"
        if submitted_from and submitted_until:
            clause = arxiv_submitted_clause(parse_iso_date(submitted_from), parse_iso_date(submitted_until))
            query = f"{query} AND {clause}"

        params = {
            "search_query": query,
            "start": 0,
            "max_results": self.limit,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"

        try:
            text = await self._http.get_text(url)
            if not text:
                return []
            feed = feedparser.parse(text)
        except Exception as e:
            logger.warning("Error fetching arXiv papers: %s", e)
            return []

        if feed.bozo and feed.bozo_exception:
            logger.info("Warning: Feed parsing issue: %s", feed.bozo_exception)

        results = []
        for entry in feed.entries:
            result = self._parse_entry(entry)
            if result:
                results.append(result)

        return results

    async def fetch_by_keywords(self, keywords: list[str]) -> list[dict]:
        """Fetch papers matching specific keywords.

        Args:
            keywords: List of search keywords.

        Returns:
            List of paper dicts.
        """
        cat_query = " OR ".join([f"cat:{cat}" for cat in self.categories])
        terms = " OR ".join([f'ti:"{kw}" OR abs:"{kw}"' for kw in keywords])
        query = f"({cat_query}) AND ({terms})"

        params = {
            "search_query": query,
            "start": 0,
            "max_results": self.limit,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"

        try:
            text = await self._http.get_text(url)
            if not text:
                return []
            feed = feedparser.parse(text)
        except Exception as e:
            logger.warning("Error fetching arXiv papers: %s", e)
            return []

        results = []
        for entry in feed.entries:
            result = self._parse_entry(entry)
            if result:
                results.append(result)

        return results

    def _parse_entry(self, entry: dict) -> Optional[dict]:
        """Parse an entry from the arXiv feed."""
        try:
            arxiv_id = entry.id.split("/abs/")[-1]

            published = entry.get("published", "")
            if published:
                try:
                    pub_date = datetime.strptime(published, "%Y-%m-%dT%H:%M:%SZ")
                    published = pub_date.isoformat()
                except ValueError:
                    pass

            categories = [tag.term for tag in entry.get("tags", [])]
            authors = []
            affiliations = []
            seen_affs = set()
            for author in entry.get("authors", []):
                name = author.get("name", "") if isinstance(author, dict) else getattr(author, "name", "")
                if name:
                    authors.append(name)
                aff = (
                    author.get("arxiv_affiliation") or author.get("affiliation")
                    if isinstance(author, dict)
                    else getattr(author, "arxiv_affiliation", None) or getattr(author, "affiliation", None)
                )
                if isinstance(aff, str):
                    aff_clean = aff.strip()
                    if aff_clean and aff_clean not in seen_affs:
                        seen_affs.add(aff_clean)
                        affiliations.append(aff_clean)
            entry_aff = entry.get("arxiv_affiliation")
            if isinstance(entry_aff, str) and entry_aff.strip() and entry_aff.strip() not in seen_affs:
                affiliations.append(entry_aff.strip())

            pdf_link = None
            for link in entry.get("links", []):
                if link.get("type") == "application/pdf":
                    pdf_link = link.get("href")
                    break

            base_arxiv_id = arxiv_id.split("v")[0] if "v" in arxiv_id else arxiv_id
            abstract = entry.get("summary", "").replace("\n", " ").strip()

            return {
                "source": "arxiv",
                "id": arxiv_id,
                "arxiv_id": base_arxiv_id,
                "title": entry.get("title", "").replace("\n", " ").strip(),
                "authors": authors,
                "affiliations": affiliations,
                "summary": abstract,
                "abstract": abstract,
                "categories": categories,
                "created_at": published,
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "arxiv_url": f"https://arxiv.org/abs/{base_arxiv_id}",
                "pdf_url": pdf_link,
            }
        except Exception as e:
            logger.info("Error parsing arXiv entry: %s", e)
            return None
