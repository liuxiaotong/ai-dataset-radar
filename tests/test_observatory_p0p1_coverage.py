"""Unit tests for Observatory P0 + P1 upgrades:
  - P0: Epoch in_eci=False recovery, CMU TheAgentCompany allowlist, superseded_by & family dedup,
        zero-post-release-followup censoring guard, 2025 vs 2026 window split, Epoch ECI reference
  - P0: Every Eval Ever models.parquet date hygiene gate (future / pre-2018 / -01-01 / corrupted / slug conflict)
  - P0: Unified 12/14/16 source count & D3-5=A per-source license attribution (no blanket CC BY 4.0)
  - P0: Dynamic SCOPE_NOTE disclosure & full halflife_sanitizer / Gate 1 compliance
  - P1: Multi-source deduplicated KM survival analysis (with OSWorld-V2 live censoring date update)
  - P1: Lane 01 LiveCodeBench Pro active <70% successor + Chinese/vertical/multilingual/coding benchmarks
"""

from __future__ import annotations

import io
import zipfile

from halflife_sanitizer import (
    assert_payload_external_clean,
    audit_payload_internal_planning,
    audit_payload_sanitization,
)
from halflife_snapshot import SCOPE_NOTE, build_halflife_snapshot, format_halflife_prompt_section
from refresh_observatory import validate_gate1_schema_and_sanitization
from scrapers.benchmarks import (
    build_model_release_dates_table,
    parse_arc_prize_data,
    parse_cybergym_payloads,
    parse_eee_rows,
    parse_kernelbench_models,
    parse_livebench_v2_releases,
    parse_lmarena_tables,
    parse_osworld_v2_payload,
    parse_tau_submissions,
    parse_terminal_bench_payload,
    validate_model_release_date,
)
from scrapers.epoch_benchmarks import (
    EXCLUDED_VENDOR_BENCHMARK_FILES,
    parse_epoch_benchmark_zip,
)
from scrapers.swebench import parse_swebench_leaderboards


def _csv_rows(rows: list[tuple[str, float, str]], col: str = "mean_score") -> str:
    return "\n".join([f"Model version,{col},Release date"] + [f"{m},{s},{d}" for m, s, d in rows])


def _build_p0p1_epoch_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "benchmark_metadata.csv",
            "\n".join(
                [
                    "benchmark,in_eci,source_file,score_column,release_date,superseded_by",
                    "Classic2019,True,classic2019.csv,mean_score,2019-07-24,",
                    "BoolQ,False,,,2019-05-24,",
                    "GPQA diamond,True,gpqa_diamond.csv,Best score (across scorers),2023-11-20,",
                    "The Agent Company,True,the_agent_company_external.csv,% Resolved,2024-12-18,",
                    "SWE-Bench verified,False,,,2024-08-13,",
                    "ARC-AGI-2,True,arc_agi_2_external.csv,Score,2025-03-24,",
                    "WeirdML,True,weirdml_external.csv,Accuracy,2025-01-16,",
                    "WeirdML v3,True,weirdml_v3_external.csv,Max performance,2026-09-18,",
                    "FrontierMath-2025-02-28-Private,True,frontiermath.csv,mean_score,2025-02-28,FrontierMath-Tiers-1-3-v2-Private",
                    "OSWorld 2.0,True,osworld_2_external.csv,Binary accuracy,2026-06-26,",
                    "CL-bench,True,cl_bench_external.csv,Overall,2026-02-03,",
                    "CL-bench Life,True,cl_bench_life_external.csv,Overall,2026-04-29,",
                    "HLE,False,,,2025-01-23,",
                    "CritPt,False,,,2025-09-30,",
                    "EnigmaEval,False,,,2025-02-13,",
                    "AlgoTune,False,,,2025-07-19,",
                    "CursorBench,False,,,2026-03-11,",
                    "FrontierMath-Erdos,False,,,2026-09-03,",
                    "MindCube,False,,,2025-06-26,",
                    "SpireClimb,True,spireclimb.csv,mean_score,2026-10-14,",
                    "APEX-Agents,True,apex_agents_external.csv,Pass@1 score,2026-01-21,",
                    "VideoMME,False,,,2024-05-31,",
                ]
            ),
        )
        zf.writestr(
            "epoch_capabilities_index/edi_scores.csv",
            "\n".join(
                [
                    "benchmark_name,edi,estimated_slope_scaled",
                    "GPQA diamond,134.0,0.1174",
                    "WeirdML v3,167.6,0.1670",
                    "OSWorld 2.0,169.5,0.1561",
                    "CL-bench,179.6,0.0518",
                    "SpireClimb,175.0,0.2200",
                ]
            ),
        )

        # 2019-2022: Classic2019 (26.6m event) + non-ECI BoolQ (28.6m event)
        zf.writestr(
            "classic2019.csv",
            _csv_rows([("M1", 0.35, "2019-08-01"), ("M2", 0.55, "2020-06-01"), ("M3", 0.72, "2021-10-11"), ("M4", 0.85, "2022-05-01"), ("M5", 0.90, "2023-01-01")]),
        )
        zf.writestr(
            "bool_q_external.csv",
            _csv_rows([("M1", 0.55, "2019-11-05"), ("M2", 0.65, "2020-08-01"), ("M3", 0.75, "2021-10-11"), ("M4", 0.88, "2022-11-01"), ("M5", 0.91, "2024-08-17")], col="Score"),
        )
        # 2023-2024: GPQA (12.9m event) + TheAgentCompany (9.4m censored) + non-ECI SWE-Bench verified (9.3m event)
        zf.writestr(
            "gpqa_diamond.csv",
            _csv_rows([("M1", 0.35, "2023-12-01"), ("M2", 0.52, "2024-06-20"), ("M3", 0.72, "2024-12-17"), ("M4", 0.88, "2025-10-01"), ("M5", 0.968, "2026-12-21")], col="Best score (across scorers)"),
        )
        zf.writestr(
            "the_agent_company_external.csv",
            _csv_rows([("M1", 0.12, "2024-12-20"), ("M2", 0.24, "2025-02-05"), ("M3", 0.31, "2025-05-06"), ("M4", 0.41, "2025-09-25"), ("M5", 0.429, "2025-09-29")], col="% Resolved"),
        )
        zf.writestr(
            "swe_bench_verified.csv",
            _csv_rows([("M1", 0.33, "2024-11-20"), ("M2", 0.52, "2025-02-24"), ("M3", 0.72, "2025-05-22"), ("M4", 0.80, "2025-12-01"), ("M5", 0.835, "2026-06-16")]),
        )
        # 2025-2026 ECI events + duplicates + superseded + stale OSWorld 2.0
        zf.writestr(
            "arc_agi_2_external.csv",
            _csv_rows([("M1", 0.15, "2025-04-01"), ("M2", 0.52, "2025-12-01"), ("M3", 0.74, "2026-02-12"), ("M4", 0.90, "2026-09-01"), ("M5", 0.958, "2026-12-21")], col="Score"),
        )
        zf.writestr(
            "weirdml_external.csv",
            _csv_rows([("M1", 0.25, "2025-02-01"), ("M2", 0.55, "2025-06-01"), ("M3", 0.74, "2025-12-11"), ("M4", 0.88, "2026-05-01"), ("M5", 0.936, "2026-09-03")], col="Accuracy"),
        )
        zf.writestr(
            "weirdml_v3_external.csv",
            "\n".join(
                [
                    "Model version,Score,Max performance,Release date",
                    "M1,0.18,0.30,2026-09-20",
                    "M2,0.24,0.42,2026-10-01",
                    "M3,0.31,0.52,2026-10-15",
                    "M4,0.38,0.61,2026-11-01",
                    "M5,0.431,0.653,2026-11-09",
                ]
            ),
        )
        zf.writestr(
            "frontiermath.csv",
            _csv_rows([("M1", 0.12, "2025-03-01"), ("M2", 0.25, "2025-06-01"), ("M3", 0.38, "2025-10-01"), ("M4", 0.48, "2026-02-01"), ("M5", 0.524, "2026-05-28")]),
        )
        zf.writestr(
            "osworld_2_external.csv",
            _csv_rows([("M1", 0.08, "2026-06-27"), ("M2", 0.14, "2026-07-02"), ("M3", 0.19, "2026-07-09"), ("M4", 0.29, "2026-07-15"), ("M5", 0.314, "2026-07-24")], col="Binary accuracy"),
        )
        zf.writestr(
            "cl_bench_external.csv",
            _csv_rows([("M1", 0.18, "2026-02-05"), ("M2", 0.20, "2026-02-15"), ("M3", 0.22, "2026-03-01"), ("M4", 0.25, "2026-03-15"), ("M5", 0.279, "2026-03-31")], col="Overall"),
        )
        zf.writestr(
            "cl_bench_life_external.csv",
            _csv_rows([("M1", 0.10, "2026-01-01"), ("M2", 0.14, "2026-02-01"), ("M3", 0.17, "2026-03-01"), ("M4", 0.20, "2026-04-01"), ("M5", 0.222, "2026-04-24")], col="Overall"),
        )
        zf.writestr(
            "spireclimb.csv",
            _csv_rows([("M1", 0.20, "2026-10-20"), ("M2", 0.35, "2026-11-01"), ("M3", 0.52, "2026-11-18"), ("M4", 0.66, "2026-12-11"), ("M5", 0.77, "2026-12-21")]),
        )
        # 2025-2026 recovered non-ECI hard benchmarks (unsaturated)
        zf.writestr(
            "hle_external.csv",
            _csv_rows([("M1", 0.12, "2025-02-01"), ("M2", 0.24, "2025-08-01"), ("M3", 0.38, "2026-03-01"), ("M4", 0.51, "2026-09-03"), ("M5", 0.548, "2026-10-07")], col="Score"),
        )
        zf.writestr(
            "critpt_external.csv",
            _csv_rows([("M1", 0.08, "2025-10-01"), ("M2", 0.14, "2026-01-01"), ("M3", 0.22, "2026-05-01"), ("M4", 0.31, "2026-09-01"), ("M5", 0.360, "2026-11-10")], col="Score"),
        )
        zf.writestr(
            "enigma_eval_external.csv",
            _csv_rows([("M1", 0.10, "2025-03-01"), ("M2", 0.18, "2025-08-01"), ("M3", 0.25, "2026-01-01"), ("M4", 0.34, "2026-05-01"), ("M5", 0.393, "2026-07-09")], col="Score"),
        )
        zf.writestr(
            "algotune_external.csv",
            _csv_rows([("M1", 0.005, "2025-08-01"), ("M2", 0.009, "2025-10-01"), ("M3", 0.012, "2025-12-01"), ("M4", 0.016, "2026-01-15"), ("M5", 0.020, "2026-03-05")], col="Score"),
        )
        zf.writestr(
            "cursorbench_external.csv",
            _csv_rows([("M1", 0.35, "2026-07-09"), ("M2", 0.48, "2026-08-15"), ("M3", 0.55, "2026-09-22"), ("M4", 0.62, "2026-11-10"), ("M5", 0.677, "2026-12-21")], col="Score"),
        )
        zf.writestr(
            "frontiermath_erdos.csv",
            _csv_rows([("M1", 0.05, "2026-09-10"), ("M2", 0.11, "2026-10-01"), ("M3", 0.18, "2026-10-25"), ("M4", 0.28, "2026-11-20"), ("M5", 0.368, "2026-12-21")]),
        )
        # Zero post-release follow-up (latest_eval_date 2025-05-22 < release_date 2025-06-26)
        zf.writestr(
            "mindcube_external.csv",
            _csv_rows([("M1", 0.20, "2024-06-13"), ("M2", 0.28, "2024-10-01"), ("M3", 0.35, "2025-01-01"), ("M4", 0.42, "2025-03-01"), ("M5", 0.467, "2025-05-22")], col="Overall score"),
        )
        # Red-line excluded files (must NEVER enter outputs)
        zf.writestr(
            "apex_agents_external.csv",
            _csv_rows([("M1", 0.30, "2026-02-01"), ("M2", 0.50, "2026-05-01"), ("M3", 0.65, "2026-08-01"), ("M4", 0.78, "2026-10-01"), ("M5", 0.842, "2026-12-11")], col="Pass@1 score"),
        )
        zf.writestr(
            "video_mme_external.csv",
            _csv_rows([("M1", 0.45, "2024-06-01"), ("M2", 0.60, "2024-08-01"), ("M3", 0.72, "2024-10-01"), ("M4", 0.80, "2025-02-01"), ("M5", 0.87, "2025-06-18")], col="Overall (no subtitles)"),
        )
    return buf.getvalue()


def test_p0_epoch_recovers_non_eci_allows_the_agent_company_and_dedups_km() -> None:
    assert "the_agent_company_external.csv" not in EXCLUDED_VENDOR_BENCHMARK_FILES
    assert "apex_agents_external.csv" in EXCLUDED_VENDOR_BENCHMARK_FILES
    assert "video_mme_external.csv" in EXCLUDED_VENDOR_BENCHMARK_FILES

    parsed = parse_epoch_benchmark_zip(_build_p0p1_epoch_zip(), snapshot_date="2026-12-26")
    assert parsed["status"] == "ok"
    assert parsed["license"] == "CC BY 4.0"
    assert_payload_external_clean(parsed, context="p0p1_epoch_zip")

    audit = parsed["methodology_audit"]
    recovered = set(audit["non_eci_recovered"]["benchmarks"])
    assert {"BoolQ", "SWE-Bench verified", "HLE", "CritPt", "EnigmaEval", "AlgoTune", "CursorBench", "FrontierMath-Erdos", "MindCube"}.issubset(recovered)
    assert "VideoMME" not in recovered

    km_names = {r["benchmark"] for r in parsed["km_benchmark_records"]}
    # Recovered non-ECI & CMU TheAgentCompany enter KM
    assert {"BoolQ", "The Agent Company", "SWE-Bench verified", "HLE", "CritPt", "EnigmaEval", "AlgoTune", "CursorBench", "FrontierMath-Erdos"}.issubset(km_names)
    # Red-line excluded, superseded_by, family duplicates, and pre-release-only censored are excluded from KM
    assert "APEX-Agents" not in km_names
    assert "VideoMME" not in km_names
    assert "FrontierMath-2025-02-28-Private" in audit["km_hygiene_exclusions"]["superseded_excluded"]
    assert "FrontierMath-2025-02-28-Private" not in km_names
    assert {"WeirdML v3", "CL-bench Life"}.issubset(set(audit["km_hygiene_exclusions"]["family_duplicate_excluded"]))
    assert "WeirdML v3" not in km_names and "CL-bench Life" not in km_names
    assert "MindCube" in audit["km_hygiene_exclusions"]["pre_release_only_censored_excluded"]
    assert "MindCube" not in km_names

    # Reference Epoch ECI-only subset is retained transparently alongside Epoch Full
    eci_sub = audit["epoch_eci_subset_km"]
    full_total = sum(c["km_rel_to_70"]["n"] for c in parsed["cohorts"])
    assert eci_sub["total_n"] < full_total
    assert set(audit["adjacent_log_rank_rel_to_70"].keys()) == {
        "2019-2022_vs_2025-2026",
        "2019-2022_vs_2023-2024",
        "2023-2024_vs_2025-2026",
    }
    split = audit["followup_window_split_2025_vs_2026"]
    assert split["2025_releases"]["n"] >= 5
    assert split["2026_releases"]["n"] >= 3


def test_p0_eee_date_hygiene_gate_filters_corrupted_placeholder_and_future_dates() -> None:
    # Direct validator checks
    assert validate_model_release_date("openai/o1", "2024-01-01", max_date="2026-12-26") == (None, "placeholder_jan1")
    assert validate_model_release_date("xai/grok-4", "2024-07-09", max_date="2026-12-26") == (None, "known_corrupted_date")
    assert validate_model_release_date("xai/grok-4", "2025-07-09", max_date="2026-12-26") == ("2025-07-09", "")
    assert validate_model_release_date("demo/future-model", "2027-01-15", max_date="2026-12-26") == (None, "future_date")
    assert validate_model_release_date("demo/old-model", "2016-06-01", max_date="2026-12-26") == (None, "pre_2018_date")
    assert validate_model_release_date("demo/model-2026-05-10", "2024-05-10", max_date="2026-12-26") == (None, "slug_date_mismatch")

    models_rows = [
        {"model_key": "openai/o1", "model_id": "openai/o1", "display_name": "o1", "release_date": "2024-01-01"},
        {"model_key": "xai/grok-4", "model_id": "xai/grok-4", "display_name": "Grok 4", "release_date": "2024-07-09"},
        {"model_key": "xai/grok-3", "model_id": "xai/grok-3", "display_name": "Grok 3", "release_date": "2024-06-01"},
        {"model_key": "future/m1", "model_id": "future/m1", "display_name": "Future", "release_date": "2027-05-01"},
        {"model_key": "ancient/m0", "model_id": "ancient/m0", "display_name": "Old", "release_date": "2017-03-01"},
        {"model_key": "org/model-2026-06-01", "model_id": "org/model-2026-06-01", "display_name": "Bad", "release_date": "2024-06-01"},
        {"model_key": "m/clean-a", "model_id": "m/clean-a", "display_name": "Clean A", "release_date": "2024-05-13"},
        {"model_key": "m/clean-b", "model_id": "m/clean-b", "display_name": "Clean B", "release_date": "2025-02-19"},
    ]
    rel_map, meta = build_model_release_dates_table(models_rows, snapshot_date="2026-12-26")
    assert meta["dated_models_count"] == 2
    dh = meta["date_hygiene"]
    assert dh["rejected_placeholder_jan1_count"] == 1
    assert dh["rejected_known_corrupted_count"] == 2
    assert dh["rejected_future_count"] == 1
    assert dh["rejected_pre_2018_count"] == 1
    assert dh["rejected_slug_mismatch_count"] == 1
    assert dh["total_rejected_count"] == 6
    assert "openai/o1" not in rel_map
    assert "xai/grok-4" not in rel_map
    assert rel_map["m/clean-a"] == "2024-05-13"

    # MMMU must NOT produce bogus 0.0m 50->70 crossing from 2024-01-01 placeholder
    summary, _ = parse_eee_rows(
        models_rows=models_rows,
        evals_view_rows=[
            {"evaluation_id": "vals-ai%2Fmmmu", "scored_models_count": 3, "top_score": 0.90},
            {"evaluation_id": "paperswithcode%2Fswe-bench-pro", "scored_models_count": 10, "top_score": 0.93},
            {"evaluation_id": "paperswithcode%2Fvideo-mme", "scored_models_count": 10, "top_score": 0.87},
        ],
        eval_results_rows=[
            {"evaluation_id": "vals-ai%2Fmmmu", "model_key": "openai/o1", "score_canonical": 0.78, "is_slice": False, "is_headline": True, "lower_is_better": False},
            {"evaluation_id": "vals-ai%2Fmmmu", "model_key": "m/clean-a", "score_canonical": 0.56, "is_slice": False, "is_headline": True, "lower_is_better": False},
            {"evaluation_id": "vals-ai%2Fmmmu", "model_key": "m/clean-b", "score_canonical": 0.72, "is_slice": False, "is_headline": True, "lower_is_better": False},
            {"evaluation_id": "paperswithcode%2Fswe-bench-pro", "model_key": "m/clean-b", "score_canonical": 0.93, "is_slice": False, "is_headline": True, "lower_is_better": False},
            {"evaluation_id": "paperswithcode%2Fvideo-mme", "model_key": "m/clean-b", "score_canonical": 0.87, "is_slice": False, "is_headline": True, "lower_is_better": False},
        ],
        snapshot_date="2026-12-26",
    )
    by_id = {b["id"]: b for b in summary["benchmarks"]}
    assert by_id["eee_mmmu"]["earliest_date"] == "2024-05-13"
    assert by_id["eee_mmmu"]["cross_70_date"] == "2025-02-19"
    assert by_id["eee_mmmu"]["months_50_to_70"] > 8.0
    # Excluded anomalous / academic-media evaluation IDs never appear
    assert all("swe_bench_pro" not in b["id"] and "video_mme" not in b["id"] for b in summary["benchmarks"])
    assert_payload_external_clean(summary, context="eee_date_hygiene")


def test_p1_multi_source_km_lane01_livecodebench_pro_and_full_compliance() -> None:
    epoch = parse_epoch_benchmark_zip(_build_p0p1_epoch_zip(), snapshot_date="2026-12-26")
    # Add realistic 2025 crossing benchmarks to the synthetic KM pool so 2025-2026 KM crosses S=0.50
    for idx, (rel, c70, dur) in enumerate(
        [
            ("2025-01-15", "2025-10-15", 9.0),
            ("2025-02-01", "2025-12-01", 10.0),
            ("2025-03-01", "2026-01-15", 10.5),
            ("2025-04-01", "2026-03-01", 11.0),
            ("2025-05-01", "2026-04-15", 11.5),
            ("2025-06-01", "2026-06-01", 12.0),
        ],
        start=1,
    ):
        epoch["km_benchmark_records"].append(
            {
                "benchmark": f"SynthCross2025-{idx}",
                "source_id": "epoch_ai",
                "in_eci": True,
                "era": "2025-2026",
                "release_date": rel,
                "release_year": 2025,
                "km_domain": "Math_Science",
                "is_event": True,
                "duration_months": dur,
                "cross_70_date": c70,
                "latest_eval_date": "2026-12-21",
                "peak_sota": 82.0,
            }
        )

    # Build rich EEE rows covering all new P1 benchmarks + KM-only extras (>=5 dated points each)
    models_rows = [
        {"model_key": f"m{i}", "model_id": f"m{i}", "display_name": f"M{i}", "release_date": d}
        for i, d in enumerate(
            [
                "2023-11-06",
                "2024-05-13",
                "2024-09-17",
                "2024-12-20",
                "2025-02-19",
                "2025-08-07",
                "2025-12-11",
                "2026-02-16",
                "2026-04-08",
                "2026-10-13",
                "2026-12-18",
            ],
            start=1,
        )
    ]

    def _pts(eid: str, pairs: list[tuple[str, float]]) -> list[dict]:
        return [
            {
                "evaluation_id": eid,
                "model_key": mk,
                "model_id": mk,
                "score_canonical": sc,
                "is_slice": False,
                "is_headline": True,
                "lower_is_better": False,
                "collection_id": "eee",
            }
            for mk, sc in pairs
        ]

    eval_results_rows = (
        _pts("livecodebenchpro%2Flivecodebench-pro", [("m5", 0.22), ("m6", 0.35), ("m7", 0.45), ("m8", 0.49), ("m10", 0.527)])
        + _pts("paperswithcode%2Fbrowsecomp-zh", [("m6", 0.40), ("m7", 0.65), ("m8", 0.727), ("m9", 0.78), ("m10", 0.851)])
        + _pts("llm-stats%2Fhealthbench-hard", [("m6", 0.12), ("m7", 0.18), ("m8", 0.22), ("m9", 0.26), ("m10", 0.30)])
        + _pts("vals-ai%2Ffinance-agent", [("m5", 0.35), ("m6", 0.52), ("m7", 0.60), ("m9", 0.66), ("m11", 0.695)])
        + _pts("vals-ai%2Ffinance-agent-v2", [("m6", 0.32), ("m7", 0.45), ("m8", 0.52), ("m9", 0.60), ("m10", 0.654)])
        + _pts("vals-ai%2Flegal-research-bench", [("m6", 0.35), ("m7", 0.48), ("m8", 0.55), ("m10", 0.60), ("m11", 0.620)])
        + _pts("global-mmlu-lite%2Fglobal-mmlu-lite", [("m3", 0.74), ("m4", 0.80), ("m6", 0.88), ("m9", 0.93), ("m10", 0.954)])
        + _pts("wild%2Fbigcodebench", [("m2", 0.45), ("m3", 0.50), ("m5", 0.55), ("m6", 0.58), ("m7", 0.598)])
        + _pts("paperswithcode%2Fsupergpqa", [("m6", 0.52), ("m7", 0.64), ("m8", 0.704), ("m9", 0.68), ("m10", 0.69)])
        + _pts("paperswithcode%2Fmathvista", [("m2", 0.58), ("m3", 0.705), ("m5", 0.79), ("m8", 0.86), ("m9", 0.903)])
        + _pts("vals-ai%2Fhlab", [("m6", 0.15), ("m7", 0.18), ("m8", 0.22), ("m10", 0.25), ("m11", 0.279)])
        + _pts("vals-ai%2Fmedcode", [("m6", 0.48), ("m7", 0.54), ("m8", 0.58), ("m10", 0.61), ("m11", 0.636)])
        + _pts("vals-ai%2Fmmmu", [("m2", 0.55), ("m3", 0.64), ("m5", 0.715), ("m8", 0.84), ("m10", 0.906)])
        + _pts("paperswithcode%2Fbrowsecomp", [("m6", 0.55), ("m7", 0.779), ("m8", 0.85), ("m9", 0.91), ("m10", 0.933)])
        # Overlapping with Epoch (must be deduplicated in multi_source_km!)
        + _pts("artificial-analysis-llms%2Fhle", [("m5", 0.20), ("m6", 0.35), ("m7", 0.50), ("m9", 0.62), ("m10", 0.743)])
        + _pts("artificial-analysis-llms%2Fgpqa", [("m2", 0.55), ("m4", 0.77), ("m6", 0.86), ("m9", 0.93), ("m10", 0.963)])
        # KM-only extras
        + _pts("vals-ai%2Flegalbench", [("m1", 0.804), ("m2", 0.82), ("m5", 0.86), ("m8", 0.88), ("m11", 0.900)])
        + _pts("artificial-analysis-llms%2Flivecodebench", [("m2", 0.45), ("m3", 0.55), ("m4", 0.734), ("m6", 0.86), ("m7", 0.917)])
        + _pts("vals-ai%2Fcorp-fin-v2", [("m6", 0.55), ("m7", 0.62), ("m8", 0.67), ("m9", 0.713), ("m10", 0.732)])
        + _pts("hf-open-llm-v2%2Fmusr", [("m1", 0.45), ("m2", 0.50), ("m3", 0.54), ("m5", 0.58), ("m6", 0.602)])
    )
    eee, _ = parse_eee_rows(
        models_rows=models_rows,
        evals_view_rows=[],
        eval_results_rows=eval_results_rows,
        snapshot_date="2026-12-26",
    )

    swe = parse_swebench_leaderboards(
        {"leaderboards": [{"name": "Verified", "results": [{"date": "2024-10-28", "resolved": 50.0}, {"date": "2026-02-26", "resolved": 79.2}]}]},
        snapshot_date="2026-12-26",
    )
    arc = parse_arc_prize_data(
        [
            {"datasetId": "v2_Semi_Private", "modelId": "a2", "score": 0.74},
            {"datasetId": "v3_Semi_Private", "modelId": "a3a", "score": 0.55},
            {"datasetId": "v3_Semi_Private", "modelId": "a3b", "score": 0.82},
        ],
        [
            {"id": "a2", "providerId": "P", "modelReleaseDate": "2026-02-03"},
            {"id": "a3a", "providerId": "P", "modelReleaseDate": "2026-09-02"},
            {"id": "a3b", "providerId": "P", "modelReleaseDate": "2026-11-09"},
        ],
        snapshot_date="2026-12-26",
    )
    lb = parse_livebench_v2_releases(
        {"20261216": "model,long_agentic,coding\nm1,82.9,88.0\n"},
        snapshot_date="2026-12-26",
    )
    tau = parse_tau_submissions(
        {
            "submissions": [
                ("s1", {"submission_date": "2026-08-04", "submission_type": "standard", "results": {"airline": {"pass_1": 88.0}, "retail": {"pass_1": 88.0}, "telecom": {"pass_1": 88.0}, "banking_knowledge": {"pass_1": 55.15, "pass_4": 35.05}}}),
            ]
        },
        snapshot_date="2026-12-26",
    )
    lma = parse_lmarena_tables(
        {"agent": [{"model_name": "X", "category": "overall", "score": 0.349, "leaderboard_publish_date": "2026-12-23"}]},
        snapshot_date="2026-12-26",
    )
    tb = parse_terminal_bench_payload(
        {"name": "4-1-0", "title": "Terminal-Bench 4.1", "updated_at": "2026-12-22T00:00:00Z"},
        [{"status": "display", "metadata": {"date": "2026-12-21", "is_router": False}, "metrics": {"accuracy": 70.3}}],
        snapshot_date="2026-12-26",
    )
    osw2 = parse_osworld_v2_payload(
        {
            "releaseVersions": ["v2.1"],
            "updatedAt": "2026-12-23",
            "datasetSize": 108,
            "results": [{"releaseVersion": "v2.1", "datasetScope": "full", "modelType": "agent", "binaryAccuracy": 47.2, "partialScore": 84.0}],
        },
        snapshot_date="2026-12-26",
    )
    kb = parse_kernelbench_models(
        {
            "generated": "2026-12-23T00:00:00Z",
            "benches": {"hard": {"problems": ["p1", "p2"]}},
            "models": [{"slug": "m", "benches": {"hard": {"total_problems": 2, "perf": 0.85, "cells": {"p1": {"correct": True, "valid": True, "verdict": "clean", "score": 0.234, "run_id": "20261223_01_p1"}, "p2": {"correct": True, "valid": True, "verdict": "clean", "score": 0.234, "run_id": "20261223_02_p2"}}}}}],
        },
        snapshot_date="2026-12-26",
    )
    cg = parse_cybergym_payloads(
        cyberbingym_obj={"instances": {"total": 100}, "results": [{"date": "2026-10", "poc": 88.0, "exploit": 20.0}]},
        exploitgym_obj={"instances": {"total": 869}, "results": [{"date": "2026-11-24", "on_target": 476}]},
        snapshot_date="2026-12-26",
    )
    ga = {
        "status": "ok",
        "latest_eval_date": "2026-12-26",
        "anchors": {
            "swe_rebench_v2": {"name": "SWE-rebench V2", "peak_sota": 82.7, "latest_date": "2026-12-11", "license": "CC BY 4.0 / MIT"},
            "androidworld": {"name": "AndroidWorld", "peak_sota": 100.0, "latest_date": "2026-11", "license": "Apache 2.0"},
            "mcpmark_verified": {"name": "MCPMark Verified", "peak_sota": 96.1, "latest_date": "2026-12-18", "license": "Apache 2.0"},
        },
    }

    snap = build_halflife_snapshot(
        epoch_data=epoch,
        swebench_data=swe,
        ats_data={"status": "ok", "tracked_boards_count": 20, "data_eval_roles_total": 112, "by_domain": []},
        marketplace_data={"status": "ok", "active_projects_total": 364, "hourly_rate_usd": {}, "by_domain": []},
        eee_data=eee,
        arc_prize_data=arc,
        livebench_data=lb,
        tau_bench_data=tau,
        lmarena_data=lma,
        terminal_bench_data=tb,
        osworld_v2_data=osw2,
        kernelbench_data=kb,
        cybergym_data=cg,
        generational_anchors_data=ga,
        snapshot_date="2026-12-26",
    )

    # 1. Zero sanitization or Gate 1 violations
    assert audit_payload_sanitization(snap) == []
    assert audit_payload_internal_planning(snap) == []
    assert validate_gate1_schema_and_sanitization(snap) == []
    assert_payload_external_clean(SCOPE_NOTE, context="default SCOPE_NOTE")

    # 2. Unified 12 / 14 / 16 source counts & D3-5=A per-source licenses
    assert len(snap["benchmark_saturation"]["source_urls"]) == 14
    assert {"androidworld", "mcpmark_verified", "swe_rebench_v2"}.issubset(snap["benchmark_saturation"]["source_urls"].keys())
    sh = snap["source_health"]
    assert sh["benchmark_sources_total"] == 12
    assert sh["benchmark_leaf_sources_total"] == 14
    assert sh["demand_sources_total"] == 2
    assert sh["leaf_sources_total"] == 16
    assert snap["p1_benchmarks"]["sources"]["livebench_v2"]["license"] == "CC BY 4.0"
    assert snap["p1_benchmarks"]["sources"]["lmarena"]["license"] == "CC BY 4.0"
    assert "unverified" in snap["p1_benchmarks"]["sources"]["arc_prize"]["license"]
    assert "unverified" in snap["benchmark_saturation"]["swebench_summary"]["license"]

    # 3. Lane 01 solved: LiveCodeBench Pro (52.7% < 70%) on right-side next_gen while Terminal-Bench 4.1 (70.3%) in legacy
    lanes = {ln["id"]: ln for ln in snap["generational_swimlanes"]["lanes"]}
    lane01 = lanes["coding_terminal"]
    assert any(x["name"] == "Terminal-Bench 4.1" for x in lane01["legacy"])
    assert [x["name"] for x in lane01["next_gen"]] == ["LiveCodeBench Pro"]
    assert lane01["has_active_successor"] is True
    assert all(float(x["sota_pct"]) < 70.0 for x in lane01["next_gen"])

    # 4. Saturation quadrants include Chinese-native, medical, legal, finance v2 (superseding v1), multilingual, coding, science
    quads = snap["saturation_quadrants"]
    active = quads["low_saturation"] + quads["climbing"] + quads["warning"] + quads["near_saturated"]
    active_names = {x["name"] for x in active}
    assert {
        "LiveCodeBench Pro",
        "BrowseComp-ZH",
        "HealthBench Hard",
        "Finance Agent v2",
        "Legal Research Bench",
        "Global-MMLU-Lite",
        "BigCodeBench",
        "SuperGPQA",
        "MathVista",
    }.issubset(active_names)
    assert "Finance Agent" not in active_names  # superseded by Finance Agent v2
    assert "LegalBench" not in active_names  # KM-only extra stays out of saturation table
    assert "Corp Fin v2" not in active_names

    # 5. Multi-source KM combines Epoch Full + unique non-Epoch, updates OSWorld 2.0 censoring date, deduplicates overlaps
    ms = snap["multi_source_km"]
    assert ms["total_n"] > ms["epoch_n"]
    assert ms["non_epoch_n"] >= 15
    assert any(u["benchmark"] == "OSWorld 2.0" and u["new_latest_date"] == "2026-12-23" for u in ms["censoring_date_updates"])
    assert "Global-MMLU-Lite" in ms["retrospective_excluded"]
    assert {"Humanity's Last Exam", "GPQA Diamond", "ARC-AGI-2"}.issubset(set(ms["dedup_skipped_overlap"]))
    assert "Vertical_Domain" in ms["domain_breakdown"]
    assert "Security" in ms["domain_breakdown"]
    assert ms["headline_metrics"]["latest_km_rel_to_70_months"] is not None
    assert "2023-2024_vs_2025-2026" in ms["headline_metrics"]["adjacent_log_rank_rel_to_70"]

    # 6. Dynamic scope_note synchronized with actual n & prompt section clean
    assert f"n={ms['total_n']}" in snap["scope_note"]["zh"]
    assert f"n={ms['total_n']}" in snap["scope_note"]["en"]
    prompt_md = format_halflife_prompt_section(snap)
    assert f"n={ms['total_n']}" in prompt_md
    assert_payload_external_clean(prompt_md, context="p1 prompt section")
