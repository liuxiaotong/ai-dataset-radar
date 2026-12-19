"""P1 pure-static frontier benchmark collectors (zero anti-bot, zero added API keys).

Batch 1 sources:
  - ``EveryEvalEverScraper``: MIT-licensed warehouse Parquet + global model release dates table
  - ``ARCPrizeScraper``: ARC-AGI-1 / 2 / 3 comparable non-adapter generational saturation
  - ``LiveBenchScraper``: LiveBench 2.0 direct livebench.ai CSVs (7 capability suites)
  - ``TauBenchScraper``: Sierra τ-bench S3 official submissions (τ² / τ³ / τ-Voice)
  - ``LMArenaScraper``: LMArena HF Parquet (Agent slope reference & WebDev Elo corroboration)
"""

from .arc_prize import ARCPrizeScraper, parse_arc_prize_data
from .common import (
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    lookup_model_release_date,
    normalize_model_key,
)
from .every_eval_ever import (
    EveryEvalEverScraper,
    build_model_release_dates_table,
    parse_eee_parquet_bytes,
    parse_eee_rows,
)
from .livebench import (
    LiveBenchScraper,
    discover_livebench_v2_releases_from_js,
    parse_livebench_v2_releases,
)
from .lmarena import (
    LMArenaScraper,
    parse_lmarena_arena_rows,
    parse_lmarena_tables,
)
from .tau_bench import TauBenchScraper, parse_tau_submissions

__all__ = [
    "ARCPrizeScraper",
    "EveryEvalEverScraper",
    "LiveBenchScraper",
    "LMArenaScraper",
    "TauBenchScraper",
    "build_model_release_dates_table",
    "classify_saturation_quadrant",
    "compute_frontier_trajectory",
    "discover_livebench_v2_releases_from_js",
    "lookup_model_release_date",
    "normalize_model_key",
    "parse_arc_prize_data",
    "parse_eee_parquet_bytes",
    "parse_eee_rows",
    "parse_livebench_v2_releases",
    "parse_lmarena_arena_rows",
    "parse_lmarena_tables",
    "parse_tau_submissions",
]
