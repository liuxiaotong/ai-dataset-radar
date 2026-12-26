"""Database operations for AI Dataset Radar."""

import json
import os
import sqlite3
import statistics
import threading
from collections import Counter
from contextlib import contextmanager
from datetime import date as _date, datetime, timedelta
from typing import Any, List, Mapping, Optional, Sequence

from utils.logging_config import get_logger

logger = get_logger("db")

# Valid column names for dynamic SQL (whitelist for security)
VALID_GROWTH_COLUMNS = {"downloads_7d_growth", "downloads_30d_growth"}


def _get_growth_column(days: int) -> str:
    """Get validated growth column name.

    Args:
        days: 7 or 30 for corresponding growth column.

    Returns:
        Valid column name.

    Raises:
        ValueError: If days is not 7 or 30.
    """
    if days not in (7, 30):
        raise ValueError(f"Invalid days value: {days}, must be 7 or 30")
    column = "downloads_7d_growth" if days == 7 else "downloads_30d_growth"
    return column


class RadarDatabase:
    """SQLite database for storing radar data and historical trends.

    Uses thread-local connections for thread safety and context managers
    for proper resource cleanup.
    """

    def __init__(self, db_path: str = "data/radar.db"):
        """Initialize database connection.

        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = db_path
        self._local = threading.local()
        dirname = os.path.dirname(db_path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        self._init_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """Get a thread-local database connection with row factory.

        Reuses existing connection for the current thread if available.
        """
        if not hasattr(self._local, "connection") or self._local.connection is None:
            self._local.connection = sqlite3.connect(self.db_path)
            self._local.connection.row_factory = sqlite3.Row
        return self._local.connection

    @contextmanager
    def _transaction(self):
        """Context manager for database transactions.

        Automatically commits on success, rolls back on error.
        """
        conn = self._get_connection()
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error("Database transaction failed: %s", e)
            raise

    def close(self):
        """Close the thread-local connection if open."""
        if hasattr(self._local, "connection") and self._local.connection:
            self._local.connection.close()
            self._local.connection = None

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - close connection."""
        self.close()
        return False

    def _init_tables(self) -> None:
        """Initialize database tables."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Datasets table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                name TEXT NOT NULL,
                author TEXT,
                url TEXT,
                created_at TEXT,
                first_seen TEXT NOT NULL,
                UNIQUE(source, dataset_id)
            )
        """)

        # Daily statistics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS daily_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                downloads INTEGER DEFAULT 0,
                likes INTEGER DEFAULT 0,
                stars INTEGER DEFAULT 0,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id),
                UNIQUE(dataset_id, date)
            )
        """)

        # Models table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                author TEXT,
                downloads INTEGER DEFAULT 0,
                likes INTEGER DEFAULT 0,
                pipeline_tag TEXT,
                url TEXT,
                first_seen TEXT NOT NULL,
                last_updated TEXT NOT NULL
            )
        """)

        # Model-Dataset relationships
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS model_datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_id INTEGER NOT NULL,
                dataset_id INTEGER NOT NULL,
                relationship TEXT DEFAULT 'training',
                discovered_at TEXT NOT NULL,
                FOREIGN KEY (model_id) REFERENCES models(id),
                FOREIGN KEY (dataset_id) REFERENCES datasets(id),
                UNIQUE(model_id, dataset_id)
            )
        """)

        # Trends table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS trends (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                downloads_7d_growth REAL,
                downloads_30d_growth REAL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id),
                UNIQUE(dataset_id, date)
            )
        """)

        # Valuable datasets table (v3)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS valuable_datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source TEXT,
                url TEXT,
                value_score INTEGER DEFAULT 0,
                sota_model_count INTEGER DEFAULT 0,
                citation_count INTEGER DEFAULT 0,
                citation_growth_rate REAL DEFAULT 0,
                model_usage_count INTEGER DEFAULT 0,
                institution TEXT,
                is_top_institution BOOLEAN DEFAULT 0,
                paper_url TEXT,
                code_url TEXT,
                domain TEXT,
                first_seen TEXT NOT NULL,
                last_updated TEXT NOT NULL
            )
        """)

        # SOTA model-dataset relationships (v3)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sota_model_datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                usage_type TEXT DEFAULT 'evaluation',
                area TEXT,
                metric_name TEXT,
                metric_value REAL,
                paper_url TEXT,
                discovered_at TEXT NOT NULL,
                UNIQUE(model_name, dataset_id)
            )
        """)

        # Citation tracking table (v3)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS citation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id TEXT NOT NULL,
                date TEXT NOT NULL,
                citation_count INTEGER DEFAULT 0,
                UNIQUE(paper_id, date)
            )
        """)

        # ATS public job board snapshots (P0 Half-Life demand-side tracking — internal only)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ats_job_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                board_key TEXT NOT NULL,
                job_id TEXT NOT NULL,
                org_group TEXT NOT NULL,
                domain_id TEXT NOT NULL,
                published_at TEXT,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                closed_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1,
                UNIQUE(board_key, job_id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS ats_snapshot_runs (
                snapshot_date TEXT PRIMARY KEY,
                boards_succeeded INTEGER NOT NULL DEFAULT 0,
                data_eval_roles_total INTEGER NOT NULL DEFAULT 0,
                new_count INTEGER NOT NULL DEFAULT 0,
                closed_count INTEGER NOT NULL DEFAULT 0,
                active_jobs_json TEXT
            )
        """)

        # Overseas expert marketplace project snapshots (P0 — internal only)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS marketplace_project_snapshots (
                project_id TEXT PRIMARY KEY,
                domain_id TEXT NOT NULL,
                date_posted TEXT,
                valid_through TEXT,
                rate_min_usd REAL,
                rate_max_usd REAL,
                detail_fetched_at TEXT,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                disappeared_at TEXT,
                is_active INTEGER NOT NULL DEFAULT 1
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS marketplace_snapshot_runs (
                snapshot_date TEXT PRIMARY KEY,
                active_count INTEGER NOT NULL DEFAULT 0,
                new_count INTEGER NOT NULL DEFAULT 0,
                closed_count INTEGER NOT NULL DEFAULT 0,
                summary_json TEXT,
                active_projects_json TEXT
            )
        """)

        # Idempotent schema migrations for pre-existing radar.db files
        for table_name, col_name, col_def in (
            ("ats_snapshot_runs", "active_jobs_json", "TEXT"),
            ("marketplace_project_snapshots", "detail_fetched_at", "TEXT"),
            ("marketplace_snapshot_runs", "active_projects_json", "TEXT"),
        ):
            cursor.execute(f"PRAGMA table_info({table_name})")
            existing_cols = {row["name"] for row in cursor.fetchall()}
            if col_name not in existing_cols:
                cursor.execute(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def}")

        # Benchmark saturation snapshots (P0 — Epoch AI + SWE-bench)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_saturation_snapshots (
                snapshot_date TEXT PRIMARY KEY,
                latest_eval_date TEXT,
                median_2025_2026_months REAL,
                summary_json TEXT
            )
        """)

        # Create indices for better query performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_daily_stats_date ON daily_stats(date)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_daily_stats_dataset ON daily_stats(dataset_id)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trends_date ON trends(date)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_models_downloads ON models(downloads DESC)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_valuable_datasets_score ON valuable_datasets(value_score DESC)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_sota_model_datasets_dataset ON sota_model_datasets(dataset_id)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_ats_jobs_active ON ats_job_snapshots(board_key, is_active)"
        )
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_mkt_projects_active ON marketplace_project_snapshots(is_active)"
        )

    # Dataset operations
    def upsert_dataset(
        self,
        source: str,
        dataset_id: str,
        name: str,
        author: Optional[str] = None,
        url: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> int:
        """Insert or update a dataset record.

        Returns:
            The database ID of the dataset.
        """
        with self._transaction() as conn:
            cursor = conn.cursor()
            now = datetime.now().isoformat()

            cursor.execute(
                """
                INSERT INTO datasets (source, dataset_id, name, author, url, created_at, first_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source, dataset_id) DO UPDATE SET
                    name = excluded.name,
                    author = excluded.author,
                    url = excluded.url
                """,
                (source, dataset_id, name, author, url, created_at, now),
            )

            # Get the ID of the inserted/updated record
            cursor.execute(
                "SELECT id FROM datasets WHERE source = ? AND dataset_id = ?",
                (source, dataset_id),
            )
            result = cursor.fetchone()
            return result["id"]

    def get_dataset(self, source: str, dataset_id: str) -> Optional[dict]:
        """Get a dataset by source and ID."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM datasets WHERE source = ? AND dataset_id = ?",
            (source, dataset_id),
        )
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_dataset_by_id(self, db_id: int) -> Optional[dict]:
        """Get a dataset by database ID."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM datasets WHERE id = ?", (db_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def get_all_datasets(self, source: Optional[str] = None) -> list[dict]:
        """Get all datasets, optionally filtered by source."""
        conn = self._get_connection()
        cursor = conn.cursor()
        if source:
            cursor.execute("SELECT * FROM datasets WHERE source = ?", (source,))
        else:
            cursor.execute("SELECT * FROM datasets")
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    def get_datasets_by_ids(self, dataset_ids: List[int]) -> list[dict]:
        """Get dataset rows by database IDs."""
        if not dataset_ids:
            return []

        conn = self._get_connection()
        cursor = conn.cursor()
        placeholders = ",".join(["?"] * len(dataset_ids))
        cursor.execute(
            f"SELECT * FROM datasets WHERE id IN ({placeholders})",
            dataset_ids,
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]

    # Daily stats operations
    def record_daily_stats(
        self,
        dataset_db_id: int,
        downloads: int = 0,
        likes: int = 0,
        stars: int = 0,
        date: Optional[str] = None,
    ) -> None:
        """Record daily statistics for a dataset."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        with self._transaction() as conn:
            conn.cursor().execute(
                """
                INSERT INTO daily_stats (dataset_id, date, downloads, likes, stars)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(dataset_id, date) DO UPDATE SET
                    downloads = excluded.downloads,
                    likes = excluded.likes,
                    stars = excluded.stars
                """,
                (dataset_db_id, date, downloads, likes, stars),
            )

    def bulk_upsert_datasets_with_stats(
        self,
        datasets: list[dict],
        date: Optional[str] = None,
    ) -> list[int]:
        """Upsert datasets and their stats in a single transaction.

        Returns database IDs that were touched.
        """
        if not datasets:
            return []

        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        recorded_ids: list[int] = []
        seen_keys: set[tuple[str, str]] = set()

        with self._transaction() as conn:
            cursor = conn.cursor()
            now = datetime.now().isoformat()

            for ds in datasets:
                dataset_id = ds.get("id") or ds.get("dataset_id")
                if not dataset_id:
                    continue

                source = ds.get("source", "huggingface")
                key = (source, dataset_id)
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                name = ds.get("name") or dataset_id.split("/")[-1]
                author = ds.get("author")
                url = ds.get("url") or ds.get("source_url")
                created_at = ds.get("created_at")

                cursor.execute(
                    """
                    INSERT INTO datasets (source, dataset_id, name, author, url, created_at, first_seen)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source, dataset_id) DO UPDATE SET
                        name = excluded.name,
                        author = excluded.author,
                        url = excluded.url,
                        created_at = COALESCE(excluded.created_at, datasets.created_at)
                    """,
                    (source, dataset_id, name, author, url, created_at, now),
                )

                cursor.execute(
                    "SELECT id FROM datasets WHERE source = ? AND dataset_id = ?",
                    (source, dataset_id),
                )
                row = cursor.fetchone()
                if not row:
                    continue

                db_id = row["id"]
                recorded_ids.append(db_id)

                cursor.execute(
                    """
                    INSERT INTO daily_stats (dataset_id, date, downloads, likes, stars)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(dataset_id, date) DO UPDATE SET
                        downloads = excluded.downloads,
                        likes = excluded.likes,
                        stars = excluded.stars
                    """,
                    (
                        db_id,
                        date,
                        ds.get("downloads", 0) or 0,
                        ds.get("likes", 0) or 0,
                        ds.get("stars", 0) or 0,
                    ),
                )

        return recorded_ids

    def get_stats_history(
        self,
        dataset_db_id: int,
        days: int = 30,
        as_of_date: Optional[str] = None,
    ) -> list[dict]:
        """Get download history for a dataset up to ``as_of_date`` (default today)."""
        conn = self._get_connection()
        cursor = conn.cursor()
        anchor = datetime.strptime(as_of_date[:10], "%Y-%m-%d") if as_of_date else datetime.now()
        cutoff = (anchor - timedelta(days=days)).strftime("%Y-%m-%d")
        upper = anchor.strftime("%Y-%m-%d")

        cursor.execute(
            """
            SELECT * FROM daily_stats
            WHERE dataset_id = ? AND date >= ? AND date <= ?
            ORDER BY date ASC
            """,
            (dataset_db_id, cutoff, upper),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_previous_stats_before(
        self,
        dataset_ids: Sequence[str],
        before_date: str,
        *,
        source: Optional[str] = None,
        max_lookback_days: int = 60,
    ) -> dict[str, dict[str, Any]]:
        """Return the latest ``daily_stats`` snapshot strictly before ``before_date`` per dataset ID."""
        clean_ids = [str(did).strip() for did in dataset_ids if str(did or "").strip()]
        if not clean_ids or not before_date:
            return {}

        anchor = datetime.strptime(before_date[:10], "%Y-%m-%d")
        cutoff = (anchor - timedelta(days=max_lookback_days)).strftime("%Y-%m-%d")
        upper = anchor.strftime("%Y-%m-%d")

        conn = self._get_connection()
        cursor = conn.cursor()
        placeholders = ",".join(["?"] * len(clean_ids))
        params: list[Any] = list(clean_ids)
        source_clause = ""
        if source:
            source_clause = " AND d.source = ?"
            params.append(source)
        params.extend([cutoff, upper])

        cursor.execute(
            f"""
            SELECT d.dataset_id, d.source, s.date, s.downloads, s.likes
            FROM datasets d
            JOIN daily_stats s ON d.id = s.dataset_id
            WHERE d.dataset_id IN ({placeholders}){source_clause}
              AND s.date >= ? AND s.date < ?
            ORDER BY d.dataset_id ASC, s.date DESC
            """,
            params,
        )
        prev_by_id: dict[str, dict[str, Any]] = {}
        for row in cursor.fetchall():
            did = row["dataset_id"]
            if did not in prev_by_id:
                prev_by_id[did] = {
                    "date": row["date"],
                    "downloads": row["downloads"] or 0,
                    "likes": row["likes"] or 0,
                    "source": row["source"],
                }
        return prev_by_id

    def get_download_movers(
        self,
        current_datasets: Sequence[Mapping[str, Any]],
        current_date: str,
        *,
        max_lookback_days: int = 60,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Compute Download Movers by comparing ``current_datasets`` against prior ``daily_stats`` in ``radar.db``."""
        if not current_datasets or not current_date:
            return []

        curr_by_id: dict[str, Mapping[str, Any]] = {}
        for ds in current_datasets:
            if not isinstance(ds, Mapping):
                continue
            did = str(ds.get("id") or ds.get("dataset_id") or "").strip()
            if did:
                curr_by_id[did] = ds

        prev_map = self.get_previous_stats_before(
            list(curr_by_id.keys()),
            before_date=current_date,
            max_lookback_days=max_lookback_days,
        )
        movers: list[dict[str, Any]] = []
        for did, prev in prev_map.items():
            prev_dl = int(prev.get("downloads") or 0)
            curr_dl = int(curr_by_id[did].get("downloads") or 0)
            delta = curr_dl - prev_dl
            if delta == 0:
                continue
            growth = (delta / prev_dl * 100.0) if prev_dl > 0 else float("inf")
            movers.append(
                {
                    "id": did,
                    "prev_downloads": prev_dl,
                    "curr_downloads": curr_dl,
                    "delta": delta,
                    "growth_pct": growth,
                    "prev_date": prev.get("date", ""),
                }
            )
        movers.sort(key=lambda x: abs(x["delta"]), reverse=True)
        return movers[:limit]

    # Model operations
    def upsert_model(
        self,
        model_id: str,
        name: str,
        author: Optional[str] = None,
        downloads: int = 0,
        likes: int = 0,
        pipeline_tag: Optional[str] = None,
        url: Optional[str] = None,
    ) -> int:
        """Insert or update a model record."""
        now = datetime.now().isoformat()

        with self._transaction() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO models (model_id, name, author, downloads, likes, pipeline_tag, url, first_seen, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    name = excluded.name,
                    author = excluded.author,
                    downloads = excluded.downloads,
                    likes = excluded.likes,
                    pipeline_tag = excluded.pipeline_tag,
                    url = excluded.url,
                    last_updated = excluded.last_updated
                """,
                (model_id, name, author, downloads, likes, pipeline_tag, url, now, now),
            )

            cursor.execute("SELECT id FROM models WHERE model_id = ?", (model_id,))
            result = cursor.fetchone()
            return result["id"]

    def get_model(self, model_id: str) -> Optional[dict]:
        """Get a model by ID."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM models WHERE model_id = ?", (model_id,))
        row = cursor.fetchone()

        return dict(row) if row else None

    def get_top_models(self, limit: int = 100) -> list[dict]:
        """Get top models by download count."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM models ORDER BY downloads DESC LIMIT ?",
            (limit,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # Model-Dataset relationship operations
    def add_model_dataset_link(
        self,
        model_db_id: int,
        dataset_db_id: int,
        relationship: str = "training",
    ) -> None:
        """Link a model to a dataset."""
        now = datetime.now().isoformat()

        with self._transaction() as conn:
            conn.cursor().execute(
                """
                INSERT INTO model_datasets (model_id, dataset_id, relationship, discovered_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_id, dataset_id) DO UPDATE SET
                    relationship = excluded.relationship
                """,
                (model_db_id, dataset_db_id, relationship, now),
            )

    def get_datasets_for_model(self, model_db_id: int) -> list[dict]:
        """Get all datasets linked to a model."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT d.*, md.relationship
            FROM datasets d
            JOIN model_datasets md ON d.id = md.dataset_id
            WHERE md.model_id = ?
            """,
            (model_db_id,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_models_using_dataset(self, dataset_db_id: int) -> list[dict]:
        """Get all models that use a specific dataset."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT m.*, md.relationship
            FROM models m
            JOIN model_datasets md ON m.id = md.model_id
            WHERE md.dataset_id = ?
            ORDER BY m.downloads DESC
            """,
            (dataset_db_id,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_most_used_datasets(self, limit: int = 20) -> list[dict]:
        """Get datasets ranked by how many models use them."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT d.*, COUNT(md.model_id) as model_count,
                   SUM(m.downloads) as total_model_downloads
            FROM datasets d
            JOIN model_datasets md ON d.id = md.dataset_id
            JOIN models m ON md.model_id = m.id
            GROUP BY d.id
            ORDER BY model_count DESC, total_model_downloads DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # Trend operations
    def record_trend(
        self,
        dataset_db_id: int,
        downloads_7d_growth: Optional[float] = None,
        downloads_30d_growth: Optional[float] = None,
        date: Optional[str] = None,
    ) -> None:
        """Record calculated trend for a dataset."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        with self._transaction() as conn:
            conn.cursor().execute(
                """
                INSERT INTO trends (dataset_id, date, downloads_7d_growth, downloads_30d_growth)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(dataset_id, date) DO UPDATE SET
                    downloads_7d_growth = excluded.downloads_7d_growth,
                    downloads_30d_growth = excluded.downloads_30d_growth
                """,
                (dataset_db_id, date, downloads_7d_growth, downloads_30d_growth),
            )

    def get_rising_datasets(
        self,
        min_growth: float = 0.5,
        days: int = 7,
        limit: int = 20,
        as_of_date: Optional[str] = None,
    ) -> list[dict]:
        """Get datasets with growth above threshold.

        Args:
            min_growth: Minimum growth rate (0.5 = 50%).
            days: Use 7 or 30 day growth.
            limit: Maximum results to return.
            as_of_date: Target date YYYY-MM-DD (defaults to today).

        Returns:
            List of datasets with their trend data and current downloads.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        today = as_of_date[:10] if as_of_date else datetime.now().strftime("%Y-%m-%d")

        growth_column = _get_growth_column(days)

        cursor.execute(
            f"""
            SELECT d.*, t.{growth_column} as growth, t.date as trend_date,
                   ds.downloads as current_downloads, ds.likes as current_likes
            FROM datasets d
            JOIN trends t ON d.id = t.dataset_id
            LEFT JOIN daily_stats ds ON d.id = ds.dataset_id AND ds.date = ?
            WHERE t.date = ? AND t.{growth_column} >= ?
            ORDER BY t.{growth_column} DESC
            LIMIT ?
            """,
            (today, today, min_growth, limit),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_breakthrough_datasets(
        self,
        threshold: int = 1000,
        days: int = 7,
        limit: int = 20,
        as_of_date: Optional[str] = None,
    ) -> list[dict]:
        """Get datasets that broke through from near-zero to significant downloads.

        Identifies datasets that went from <100 downloads to 1000+ downloads.

        Args:
            threshold: Download count to consider as "breakthrough" (default: 1000).
            days: Lookback period for detecting breakthroughs.
            limit: Maximum results to return.
            as_of_date: Target date YYYY-MM-DD (defaults to today).

        Returns:
            List of breakthrough datasets with growth details.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        anchor = datetime.strptime(as_of_date[:10], "%Y-%m-%d") if as_of_date else datetime.now()
        today = anchor.strftime("%Y-%m-%d")
        cutoff = (anchor - timedelta(days=days)).strftime("%Y-%m-%d")

        cursor.execute(
            """
            SELECT d.*,
                   old_stats.downloads as old_downloads,
                   new_stats.downloads as current_downloads,
                   (new_stats.downloads - COALESCE(old_stats.downloads, 0)) as download_increase
            FROM datasets d
            JOIN daily_stats new_stats ON d.id = new_stats.dataset_id AND new_stats.date = ?
            LEFT JOIN daily_stats old_stats ON d.id = old_stats.dataset_id AND old_stats.date = ?
            WHERE new_stats.downloads >= ?
              AND COALESCE(old_stats.downloads, 0) < 100
            ORDER BY download_increase DESC
            LIMIT ?
            """,
            (today, cutoff, threshold, limit),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_top_growing_datasets(
        self,
        days: int = 7,
        limit: int = 20,
        min_downloads: int = 0,
        as_of_date: Optional[str] = None,
    ) -> list[dict]:
        """Get datasets sorted by absolute download increase.

        Args:
            days: Period for growth calculation.
            limit: Maximum results.
            min_downloads: Minimum current downloads to include.
            as_of_date: Target date YYYY-MM-DD (defaults to today).

        Returns:
            List of datasets sorted by download increase.
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        today = as_of_date[:10] if as_of_date else datetime.now().strftime("%Y-%m-%d")

        growth_column = _get_growth_column(days)

        cursor.execute(
            f"""
            SELECT d.*, t.{growth_column} as growth, t.date as trend_date,
                   ds.downloads as current_downloads, ds.likes as current_likes,
                   CASE
                       WHEN t.{growth_column} = 'inf' THEN ds.downloads
                       ELSE CAST(ds.downloads * t.{growth_column} / (1 + t.{growth_column}) AS INTEGER)
                   END as download_increase
            FROM datasets d
            JOIN trends t ON d.id = t.dataset_id
            JOIN daily_stats ds ON d.id = ds.dataset_id AND ds.date = ?
            WHERE t.date = ? AND ds.downloads >= ?
                  AND t.{growth_column} IS NOT NULL AND t.{growth_column} > 0
            ORDER BY t.{growth_column} DESC
            LIMIT ?
            """,
            (today, today, min_downloads, limit),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def calculate_growth_rate(
        self,
        dataset_db_id: int,
        days: int = 7,
        as_of_date: Optional[str] = None,
        max_gap_days: Optional[int] = None,
    ) -> Optional[float]:
        """Calculate download growth rate for a dataset.

        First checks the exact ``days + 1`` lookback window; when weekly runs are
        spaced slightly farther apart (e.g. 8–14 days for a 7-day cadence), widens
        up to ``max_gap_days`` to compare against the latest prior snapshot.

        Args:
            dataset_db_id: Database ID of the dataset.
            days: Number of days to calculate growth over.
            as_of_date: Target date YYYY-MM-DD (defaults to today).
            max_gap_days: Maximum lookback days fallback for irregular weekly runs.

        Returns:
            Growth rate as a decimal (0.5 = 50% growth), or None if insufficient data.
        """
        history = self.get_stats_history(dataset_db_id, days=days + 1, as_of_date=as_of_date)

        if len(history) < 2:
            fallback_days = max_gap_days if max_gap_days is not None else (
                max(days + 1, 14) if days <= 7 else days + 7
            )
            if fallback_days > days + 1:
                widened = self.get_stats_history(
                    dataset_db_id, days=fallback_days, as_of_date=as_of_date
                )
                if len(widened) >= 2:
                    history = widened[-2:]

        if len(history) < 2:
            return None

        # Get earliest and latest stats
        earliest = history[0]
        latest = history[-1]

        old_downloads = earliest.get("downloads", 0)
        new_downloads = latest.get("downloads", 0)

        if old_downloads == 0:
            return None if new_downloads == 0 else float("inf")

        return (new_downloads - old_downloads) / old_downloads

    # Valuable dataset operations (v3)
    def upsert_valuable_dataset(
        self,
        dataset_id: str,
        name: str,
        value_score: int = 0,
        sota_model_count: int = 0,
        citation_count: int = 0,
        citation_growth_rate: float = 0,
        model_usage_count: int = 0,
        institution: Optional[str] = None,
        is_top_institution: bool = False,
        paper_url: Optional[str] = None,
        code_url: Optional[str] = None,
        domain: Optional[str] = None,
        source: Optional[str] = None,
        url: Optional[str] = None,
    ) -> None:
        """Insert or update a valuable dataset record."""
        conn = self._get_connection()
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        cursor.execute(
            """
            INSERT INTO valuable_datasets (
                id, name, source, url, value_score, sota_model_count,
                citation_count, citation_growth_rate, model_usage_count,
                institution, is_top_institution, paper_url, code_url,
                domain, first_seen, last_updated
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                value_score = excluded.value_score,
                sota_model_count = excluded.sota_model_count,
                citation_count = excluded.citation_count,
                citation_growth_rate = excluded.citation_growth_rate,
                model_usage_count = excluded.model_usage_count,
                institution = excluded.institution,
                is_top_institution = excluded.is_top_institution,
                paper_url = excluded.paper_url,
                code_url = excluded.code_url,
                domain = excluded.domain,
                last_updated = excluded.last_updated
            """,
            (
                dataset_id,
                name,
                source,
                url,
                value_score,
                sota_model_count,
                citation_count,
                citation_growth_rate,
                model_usage_count,
                institution,
                is_top_institution,
                paper_url,
                code_url,
                domain,
                now,
                now,
            ),
        )

    def get_valuable_datasets(
        self,
        min_score: int = 0,
        domain: Optional[str] = None,
        top_institution_only: bool = False,
        limit: int = 50,
    ) -> list[dict]:
        """Get valuable datasets filtered by criteria.

        Args:
            min_score: Minimum value score threshold.
            domain: Filter by domain (e.g., "robotics").
            top_institution_only: Only return datasets from top institutions.
            limit: Maximum results.

        Returns:
            List of valuable dataset records.
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = "SELECT * FROM valuable_datasets WHERE value_score >= ?"
        params = [min_score]

        if domain:
            query += " AND domain = ?"
            params.append(domain)

        if top_institution_only:
            query += " AND is_top_institution = 1"

        query += " ORDER BY value_score DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_top_valuable_datasets(self, limit: int = 20) -> list[dict]:
        """Get top valuable datasets by score."""
        return self.get_valuable_datasets(min_score=0, limit=limit)

    # SOTA model-dataset operations (v3)
    def add_sota_model_dataset(
        self,
        model_name: str,
        dataset_id: str,
        usage_type: str = "evaluation",
        area: Optional[str] = None,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        paper_url: Optional[str] = None,
    ) -> None:
        """Record a SOTA model's use of a dataset."""
        now = datetime.now().isoformat()

        with self._transaction() as conn:
            conn.cursor().execute(
                """
                INSERT INTO sota_model_datasets (
                    model_name, dataset_id, usage_type, area,
                    metric_name, metric_value, paper_url, discovered_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name, dataset_id) DO UPDATE SET
                    usage_type = excluded.usage_type,
                    metric_name = excluded.metric_name,
                    metric_value = excluded.metric_value
                """,
                (model_name, dataset_id, usage_type, area, metric_name, metric_value, paper_url, now),
            )

    def get_sota_models_for_dataset(self, dataset_id: str) -> list[dict]:
        """Get all SOTA models that use a dataset."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT * FROM sota_model_datasets
            WHERE dataset_id = ?
            ORDER BY metric_value DESC NULLS LAST
            """,
            (dataset_id,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_datasets_by_sota_count(self, limit: int = 20) -> list[dict]:
        """Get datasets ranked by number of SOTA models using them."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT dataset_id, COUNT(*) as sota_count,
                   GROUP_CONCAT(DISTINCT area) as areas
            FROM sota_model_datasets
            GROUP BY dataset_id
            ORDER BY sota_count DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # Citation history operations (v3)
    def record_citation(
        self,
        paper_id: str,
        citation_count: int,
        date: Optional[str] = None,
    ) -> None:
        """Record citation count for a paper."""
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")

        with self._transaction() as conn:
            conn.cursor().execute(
                """
                INSERT INTO citation_history (paper_id, date, citation_count)
                VALUES (?, ?, ?)
                ON CONFLICT(paper_id, date) DO UPDATE SET
                    citation_count = excluded.citation_count
                """,
                (paper_id, date, citation_count),
            )

    def get_citation_history(self, paper_id: str, days: int = 30) -> list[dict]:
        """Get citation history for a paper."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")

        cursor.execute(
            """
            SELECT * FROM citation_history
            WHERE paper_id = ? AND date >= ?
            ORDER BY date ASC
            """,
            (paper_id, cutoff),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def get_fast_growing_papers(
        self,
        min_growth_per_month: int = 10,
        limit: int = 20,
    ) -> list[dict]:
        """Get papers with rapid citation growth."""
        conn = self._get_connection()
        cursor = conn.cursor()
        today = datetime.now().strftime("%Y-%m-%d")
        month_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

        cursor.execute(
            """
            SELECT new.paper_id,
                   new.citation_count as current_citations,
                   COALESCE(old.citation_count, 0) as old_citations,
                   (new.citation_count - COALESCE(old.citation_count, 0)) as growth
            FROM citation_history new
            LEFT JOIN citation_history old ON new.paper_id = old.paper_id AND old.date = ?
            WHERE new.date = ?
              AND (new.citation_count - COALESCE(old.citation_count, 0)) >= ?
            ORDER BY growth DESC
            LIMIT ?
            """,
            (month_ago, today, min_growth_per_month, limit),
        )
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    # ── P0 Half-Life Observatory snapshot persistence (ATS, Marketplace, Benchmarks) ──

    def record_ats_snapshot(
        self,
        *,
        snapshot_date: str,
        matched_jobs: Sequence[Mapping[str, Any]],
        succeeded_board_keys: Sequence[str],
    ) -> dict[str, Any]:
        """Persist ATS role snapshot and compute rolling 7-day new/closed churn for succeeded boards."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) AS c FROM ats_snapshot_runs WHERE snapshot_date < ?",
            (snapshot_date,),
        )
        has_prior_run = (cursor.fetchone()["c"] or 0) > 0

        succeeded_set = {str(k) for k in succeeded_board_keys if k}
        prev_active_state: dict[tuple[str, str], dict[str, Any]] = {}
        if succeeded_set:
            placeholders = ",".join(["?"] * len(succeeded_set))
            cursor.execute(
                f"""
                SELECT board_key, job_id, org_group, domain_id
                FROM ats_job_snapshots
                WHERE is_active = 1 AND board_key IN ({placeholders})
                """,
                list(succeeded_set),
            )
            for row in cursor.fetchall():
                prev_active_state[(row["board_key"], row["job_id"])] = dict(row)

        # Rolling 7-day baseline: most recent run with snapshot_date <= now - 7d;
        # during initial <7d warm-up fall back to the earliest prior run.
        baseline_active: dict[tuple[str, str], dict[str, Any]] = {}
        baseline_date: Optional[str] = None
        if has_prior_run:
            cutoff_7d = (_date.fromisoformat(snapshot_date[:10]) - timedelta(days=7)).isoformat()
            cursor.execute(
                """
                SELECT snapshot_date, active_jobs_json
                FROM ats_snapshot_runs
                WHERE snapshot_date <= ? AND active_jobs_json IS NOT NULL
                ORDER BY snapshot_date DESC
                LIMIT 1
                """,
                (cutoff_7d,),
            )
            base_row = cursor.fetchone()
            if base_row is None:
                cursor.execute(
                    """
                    SELECT snapshot_date, active_jobs_json
                    FROM ats_snapshot_runs
                    WHERE snapshot_date < ? AND active_jobs_json IS NOT NULL
                    ORDER BY snapshot_date ASC
                    LIMIT 1
                    """,
                    (snapshot_date,),
                )
                base_row = cursor.fetchone()
            if base_row is not None and base_row["active_jobs_json"]:
                baseline_date = str(base_row["snapshot_date"])
                try:
                    loaded_base = json.loads(base_row["active_jobs_json"])
                    if isinstance(loaded_base, list):
                        for item in loaded_base:
                            if not isinstance(item, Mapping):
                                continue
                            bk = str(item.get("board_key") or "")
                            jid = str(item.get("job_id") or "")
                            if bk and jid and (not succeeded_set or bk in succeeded_set):
                                baseline_active[(bk, jid)] = {
                                    "board_key": bk,
                                    "job_id": jid,
                                    "org_group": str(item.get("org_group") or "data_organizations"),
                                    "domain_id": str(item.get("domain_id") or "human_data_ops"),
                                }
                except json.JSONDecodeError:
                    baseline_active = dict(prev_active_state)
            else:
                baseline_active = dict(prev_active_state)

        curr_keys: set[tuple[str, str]] = set()
        curr_records: list[dict[str, str]] = []
        curr_map: dict[tuple[str, str], dict[str, str]] = {}

        with self._transaction() as tx:
            c = tx.cursor()
            for row in matched_jobs:
                bk = str(row.get("board_key") or "")
                jid = str(row.get("job_id") or "")
                if not bk or not jid:
                    continue
                org_group = str(row.get("org_group") or "data_organizations")
                domain_id = str(row.get("domain_id") or "human_data_ops")
                pub = str(row.get("published_at") or "")
                key = (bk, jid)
                if key not in curr_keys:
                    curr_keys.add(key)
                    rec = {
                        "board_key": bk,
                        "job_id": jid,
                        "org_group": org_group,
                        "domain_id": domain_id,
                    }
                    curr_records.append(rec)
                    curr_map[key] = rec

                c.execute(
                    """
                    INSERT INTO ats_job_snapshots
                        (board_key, job_id, org_group, domain_id, published_at, first_seen, last_seen, closed_at, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, ?, NULL, 1)
                    ON CONFLICT(board_key, job_id) DO UPDATE SET
                        org_group = excluded.org_group,
                        domain_id = excluded.domain_id,
                        last_seen = excluded.last_seen,
                        closed_at = NULL,
                        is_active = 1
                    """,
                    (bk, jid, org_group, domain_id, pub, snapshot_date, snapshot_date),
                )

            # Update current active/closed state on succeeded boards
            if has_prior_run:
                for key in prev_active_state:
                    if key not in curr_keys:
                        c.execute(
                            """
                            UPDATE ats_job_snapshots
                            SET is_active = 0, closed_at = ?
                            WHERE board_key = ? AND job_id = ?
                            """,
                            (snapshot_date, key[0], key[1]),
                        )

            new_count = 0
            closed_count = 0
            group_net: Counter[str] = Counter()
            domain_new: Counter[str] = Counter()
            domain_closed: Counter[str] = Counter()
            if has_prior_run:
                for key, rec in curr_map.items():
                    if key not in baseline_active:
                        new_count += 1
                        group_net[rec["org_group"]] += 1
                        domain_new[rec["domain_id"]] += 1
                for key, base_row_item in baseline_active.items():
                    if key not in curr_keys:
                        closed_count += 1
                        group_net[base_row_item["org_group"]] -= 1
                        domain_closed[base_row_item["domain_id"]] += 1

            c.execute(
                """
                INSERT INTO ats_snapshot_runs
                    (snapshot_date, boards_succeeded, data_eval_roles_total, new_count, closed_count, active_jobs_json)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_date) DO UPDATE SET
                    boards_succeeded = excluded.boards_succeeded,
                    data_eval_roles_total = excluded.data_eval_roles_total,
                    new_count = excluded.new_count,
                    closed_count = excluded.closed_count,
                    active_jobs_json = excluded.active_jobs_json
                """,
                (
                    snapshot_date,
                    len(succeeded_set),
                    len(curr_keys),
                    new_count,
                    closed_count,
                    json.dumps(curr_records, ensure_ascii=False),
                ),
            )

        return {
            "is_baseline": not has_prior_run,
            "baseline_date": baseline_date,
            "new_count": new_count,
            "closed_count": closed_count,
            "group_net": dict(group_net),
            "domain_new": dict(domain_new),
            "domain_closed": dict(domain_closed),
        }

    def get_marketplace_projects_map(self) -> dict[str, dict[str, Any]]:
        """Return all known marketplace project rows keyed by ``project_id``."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM marketplace_project_snapshots")
        return {row["project_id"]: dict(row) for row in cursor.fetchall()}

    def record_marketplace_snapshot(
        self,
        *,
        snapshot_date: str,
        projects: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Persist current active expert marketplace listings and compute rolling 7-day churn & closed lifespans."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT COUNT(*) AS c FROM marketplace_snapshot_runs WHERE snapshot_date < ?",
            (snapshot_date,),
        )
        has_prior_run = (cursor.fetchone()["c"] or 0) > 0

        cursor.execute("SELECT * FROM marketplace_project_snapshots WHERE is_active = 1")
        prev_active_state = {row["project_id"]: dict(row) for row in cursor.fetchall()}

        # Rolling 7-day baseline: most recent run with snapshot_date <= now - 7d;
        # during initial <7d warm-up fall back to earliest prior run.
        baseline_active: dict[str, dict[str, Any]] = {}
        baseline_date: Optional[str] = None
        if has_prior_run:
            cutoff_7d = (_date.fromisoformat(snapshot_date[:10]) - timedelta(days=7)).isoformat()
            cursor.execute(
                """
                SELECT snapshot_date, active_projects_json
                FROM marketplace_snapshot_runs
                WHERE snapshot_date <= ? AND active_projects_json IS NOT NULL
                ORDER BY snapshot_date DESC
                LIMIT 1
                """,
                (cutoff_7d,),
            )
            base_row = cursor.fetchone()
            if base_row is None:
                cursor.execute(
                    """
                    SELECT snapshot_date, active_projects_json
                    FROM marketplace_snapshot_runs
                    WHERE snapshot_date < ? AND active_projects_json IS NOT NULL
                    ORDER BY snapshot_date ASC
                    LIMIT 1
                    """,
                    (snapshot_date,),
                )
                base_row = cursor.fetchone()
            if base_row is not None and base_row["active_projects_json"]:
                baseline_date = str(base_row["snapshot_date"])
                try:
                    loaded_base = json.loads(base_row["active_projects_json"])
                    if isinstance(loaded_base, list):
                        for item in loaded_base:
                            if not isinstance(item, Mapping):
                                continue
                            pid = str(item.get("project_id") or "").strip()
                            if pid:
                                baseline_active[pid] = {
                                    "project_id": pid,
                                    "domain_id": str(item.get("domain_id") or "other_specialist"),
                                }
                except json.JSONDecodeError:
                    baseline_active = dict(prev_active_state)
            else:
                baseline_active = dict(prev_active_state)

        curr_ids: set[str] = set()
        curr_records: list[dict[str, str]] = []
        curr_domains: dict[str, str] = {}

        with self._transaction() as tx:
            c = tx.cursor()
            for item in projects:
                pid = str(item.get("project_id") or "").strip()
                if not pid:
                    continue
                domain_id = str(item.get("domain_id") or "other_specialist")
                date_posted = str(item.get("date_posted") or "")
                valid_through = str(item.get("valid_through") or "")
                rate_min = item.get("rate_min_usd")
                rate_max = item.get("rate_max_usd")
                detail_fetched_at = str(item.get("detail_fetched_at") or "")
                if pid not in curr_ids:
                    curr_ids.add(pid)
                    curr_records.append({"project_id": pid, "domain_id": domain_id})
                    curr_domains[pid] = domain_id

                c.execute(
                    """
                    INSERT INTO marketplace_project_snapshots
                        (project_id, domain_id, date_posted, valid_through, rate_min_usd, rate_max_usd,
                         detail_fetched_at, first_seen, last_seen, disappeared_at, is_active)
                    VALUES (?, ?, ?, ?, ?, ?, NULLIF(?, ''), ?, ?, NULL, 1)
                    ON CONFLICT(project_id) DO UPDATE SET
                        domain_id = excluded.domain_id,
                        date_posted = COALESCE(NULLIF(excluded.date_posted, ''), marketplace_project_snapshots.date_posted),
                        valid_through = COALESCE(NULLIF(excluded.valid_through, ''), marketplace_project_snapshots.valid_through),
                        rate_min_usd = COALESCE(excluded.rate_min_usd, marketplace_project_snapshots.rate_min_usd),
                        rate_max_usd = COALESCE(excluded.rate_max_usd, marketplace_project_snapshots.rate_max_usd),
                        detail_fetched_at = COALESCE(NULLIF(excluded.detail_fetched_at, ''), marketplace_project_snapshots.detail_fetched_at),
                        last_seen = excluded.last_seen,
                        disappeared_at = NULL,
                        is_active = 1
                    """,
                    (
                        pid,
                        domain_id,
                        date_posted,
                        valid_through,
                        rate_min,
                        rate_max,
                        detail_fetched_at,
                        snapshot_date,
                        snapshot_date,
                    ),
                )

            if has_prior_run:
                for pid in prev_active_state:
                    if pid not in curr_ids:
                        c.execute(
                            """
                            UPDATE marketplace_project_snapshots
                            SET is_active = 0, disappeared_at = ?
                            WHERE project_id = ?
                            """,
                            (snapshot_date, pid),
                        )

            new_count = 0
            closed_count = 0
            domain_new: Counter[str] = Counter()
            domain_closed: Counter[str] = Counter()
            if has_prior_run:
                for pid, dom in curr_domains.items():
                    if pid not in baseline_active:
                        new_count += 1
                        domain_new[dom] += 1
                for pid, base_item in baseline_active.items():
                    if pid not in curr_ids:
                        closed_count += 1
                        domain_closed[base_item["domain_id"]] += 1

            c.execute(
                """
                INSERT INTO marketplace_snapshot_runs
                    (snapshot_date, active_count, new_count, closed_count, summary_json, active_projects_json)
                VALUES (?, ?, ?, ?, NULL, ?)
                ON CONFLICT(snapshot_date) DO UPDATE SET
                    active_count = excluded.active_count,
                    new_count = excluded.new_count,
                    closed_count = excluded.closed_count,
                    active_projects_json = excluded.active_projects_json
                """,
                (
                    snapshot_date,
                    len(curr_ids),
                    new_count,
                    closed_count,
                    json.dumps(curr_records, ensure_ascii=False),
                ),
            )

        # Compute closed-project lifespan in weeks (using date_posted if present, else first_seen)
        cursor.execute(
            """
            SELECT date_posted, first_seen, disappeared_at
            FROM marketplace_project_snapshots
            WHERE is_active = 0 AND disappeared_at IS NOT NULL
            """
        )
        lifespans: list[float] = []
        for row in cursor.fetchall():
            start_raw = (row["date_posted"] or row["first_seen"] or "")[:10]
            end_raw = (row["disappeared_at"] or "")[:10]
            if len(start_raw) == 10 and len(end_raw) == 10:
                try:
                    days_open = (_date.fromisoformat(end_raw) - _date.fromisoformat(start_raw)).days
                    if days_open >= 0:
                        lifespans.append(days_open / 7.0)
                except ValueError:
                    pass

        return {
            "is_baseline": not has_prior_run,
            "baseline_date": baseline_date,
            "new_count": new_count,
            "closed_count": closed_count,
            "domain_new": dict(domain_new),
            "domain_closed": dict(domain_closed),
            "lifespan_median_weeks": statistics.median(lifespans) if lifespans else None,
            "closed_sample_count": len(lifespans),
        }

    def save_marketplace_summary(self, snapshot_date: str, summary: Mapping[str, Any]) -> None:
        """Persist anonymized marketplace summary JSON for graceful 403/timeout fallback."""
        with self._transaction() as tx:
            tx.cursor().execute(
                """
                INSERT INTO marketplace_snapshot_runs
                    (snapshot_date, active_count, new_count, closed_count, summary_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_date) DO UPDATE SET
                    active_count = excluded.active_count,
                    new_count = excluded.new_count,
                    closed_count = excluded.closed_count,
                    summary_json = excluded.summary_json
                """,
                (
                    snapshot_date,
                    int(summary.get("active_projects_total") or 0),
                    int(summary.get("new_projects_this_week") or 0),
                    int(summary.get("closed_projects_this_week") or 0),
                    json.dumps(summary, ensure_ascii=False),
                ),
            )

    def get_latest_marketplace_summary(self) -> Optional[dict[str, Any]]:
        """Load the most recent successful anonymized marketplace summary JSON."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT summary_json FROM marketplace_snapshot_runs
            WHERE summary_json IS NOT NULL
            ORDER BY snapshot_date DESC
            LIMIT 1
            """
        )
        row = cursor.fetchone()
        if not row or not row["summary_json"]:
            return None
        try:
            loaded = json.loads(row["summary_json"])
            return loaded if isinstance(loaded, dict) else None
        except json.JSONDecodeError:
            return None

    def save_benchmark_saturation_snapshot(
        self,
        snapshot_date: str,
        summary: Mapping[str, Any],
    ) -> None:
        """Persist anonymized benchmark saturation summary snapshot."""
        headline = summary.get("headline_metrics") or {}
        with self._transaction() as tx:
            tx.cursor().execute(
                """
                INSERT INTO benchmark_saturation_snapshots
                    (snapshot_date, latest_eval_date, median_2025_2026_months, summary_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(snapshot_date) DO UPDATE SET
                    latest_eval_date = excluded.latest_eval_date,
                    median_2025_2026_months = excluded.median_2025_2026_months,
                    summary_json = excluded.summary_json
                """,
                (
                    snapshot_date,
                    str(summary.get("latest_eval_date") or ""),
                    (
                        headline.get("latest_median_months_50_to_70")
                        if headline.get("latest_median_months_50_to_70") is not None
                        else headline.get("latest_median_months_50_to_85")
                    ),
                    json.dumps(summary, ensure_ascii=False),
                ),
            )


def get_database(config: dict) -> RadarDatabase:
    """Get database instance from configuration.

    Args:
        config: Configuration dictionary.

    Returns:
        RadarDatabase instance.
    """
    db_config = config.get("database", {})
    db_path = db_config.get("path", "data/radar.db")
    return RadarDatabase(db_path)
