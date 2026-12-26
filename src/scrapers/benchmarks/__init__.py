"""Pure-static frontier benchmark collectors (P1 + P3; zero anti-bot, zero added API keys).

P1 Batch 1 sources:
  - ``EveryEvalEverScraper``: CC BY 4.0 warehouse Parquet + global model release dates table
  - ``ARCPrizeScraper``: ARC-AGI-1 / 2 / 3 comparable non-adapter generational saturation
  - ``LiveBenchScraper``: LiveBench 2.0 direct livebench.ai CSVs (7 capability suites)
  - ``TauBenchScraper``: Sierra τ-bench S3 + voice-leaderboard.json (τ² / τ³ / τ-Voice v2)
  - ``LMArenaScraper``: LMArena HF Parquet (Agent slope reference only)

P3 2026 H2 rolling live sources:
  - ``TerminalBenchScraper``: tbench.ai dynamic version discovery + Harbor API (Apache 2.0)
  - ``OSWorldV2Scraper``: osworld-v2.xlang.ai official rolling JSON (Apache 2.0)
  - ``KernelBenchScraper``: kernelbench.com GPU Hardware Roofline utilization (MIT)
  - ``CyberGymScraper``: cybergym.io CyberBinGym + ExploitGym JSON feeds (Apache 2.0)
  - ``GenerationalAnchorsScraper``: live saturated anchors (SWE-rebench V2, AndroidWorld, MCPMark Verified)
"""

from .arc_prize import ARCPrizeScraper, parse_arc_prize_data
from .common import (
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    lookup_model_release_date,
    normalize_model_key,
    stamp_source_fetch_success,
)
from .cybergym import CyberGymScraper, parse_cybergym_payloads
from .every_eval_ever import (
    EveryEvalEverScraper,
    build_model_release_dates_table,
    parse_eee_parquet_bytes,
    parse_eee_rows,
    validate_model_release_date,
)
from .generational_anchors import (
    GenerationalAnchorsScraper,
    diagnose_mcpmark_verified_html,
    diagnose_swe_rebench_html,
    parse_androidworld_csv,
    parse_mcpmark_verified_html,
    parse_swe_rebench_html,
)
from .kernelbench import KernelBenchScraper, parse_kernelbench_models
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
from .osworld_v2 import OSWorldV2Scraper, parse_osworld_v2_payload
from .tau_bench import TauBenchScraper, parse_tau_submissions, parse_tau_voice_leaderboard_json
from .terminal_bench import (
    TerminalBenchScraper,
    diagnose_terminal_bench_html_contract,
    discover_terminal_bench_latest_from_html,
    parse_terminal_bench_payload,
)

__all__ = [
    "ARCPrizeScraper",
    "CyberGymScraper",
    "EveryEvalEverScraper",
    "GenerationalAnchorsScraper",
    "KernelBenchScraper",
    "LiveBenchScraper",
    "LMArenaScraper",
    "OSWorldV2Scraper",
    "TauBenchScraper",
    "TerminalBenchScraper",
    "build_model_release_dates_table",
    "classify_saturation_quadrant",
    "compute_frontier_trajectory",
    "diagnose_mcpmark_verified_html",
    "diagnose_swe_rebench_html",
    "diagnose_terminal_bench_html_contract",
    "discover_livebench_v2_releases_from_js",
    "discover_terminal_bench_latest_from_html",
    "lookup_model_release_date",
    "normalize_model_key",
    "parse_androidworld_csv",
    "parse_arc_prize_data",
    "parse_cybergym_payloads",
    "parse_eee_parquet_bytes",
    "parse_eee_rows",
    "parse_kernelbench_models",
    "parse_livebench_v2_releases",
    "parse_lmarena_arena_rows",
    "parse_lmarena_tables",
    "parse_mcpmark_verified_html",
    "parse_osworld_v2_payload",
    "parse_swe_rebench_html",
    "parse_tau_submissions",
    "parse_tau_voice_leaderboard_json",
    "parse_terminal_bench_payload",
    "stamp_source_fetch_success",
    "validate_model_release_date",
]
