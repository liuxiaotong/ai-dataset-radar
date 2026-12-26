"""Sierra τ-bench official submission repository collector (S3 + GitHub mirror).

Fetches ``https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/manifest.json``
and per-submission JSONs (with GitHub raw fallback) covering all 5 official tracks:
  - τ² Core Text (``legacy_submissions`` + ``submissions``: airline / retail / telecom)
  - τ³ Banking Knowledge (``submissions``: ``banking_knowledge`` retrieval + policy compliance)
  - τ-Voice v1 Core (``voice_submissions``: voice tool-calling saturation proof)
  - τ-Voice Banking Knowledge (``voice_submissions``: low-saturation <40% new window)
  - τ-Voice v2 & v2-Domain (``voice_v2_submissions``, ``voice_v2_domain_submissions``)

Strictly anonymized (zero model or organization names in external outputs).
"""

from __future__ import annotations

import asyncio
import statistics
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from halflife_sanitizer import assert_payload_sanitized
from scrapers.benchmarks.common import (
    DEFAULT_BENCHMARK_UA,
    classify_saturation_quadrant,
    compute_frontier_trajectory,
    load_json_cache,
    parse_iso_date,
    save_json_cache,
    stamp_source_fetch_success,
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.tau_bench")

TAU_ATTRIBUTION = "Sierra τ-bench Public Submissions (MIT)"
TAU_LICENSE = "MIT"
TAU_PUBLIC_URL = "https://taubench.com/"
DEFAULT_TAU_VOICE_LEADERBOARD_URL = "https://taubench.com/voice-leaderboard.json"
DEFAULT_TAU_S3_BASE = "https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions"
DEFAULT_TAU_GH_BASE = (
    "https://raw.githubusercontent.com/sierra-research/tau2-bench/main/web/leaderboard/public/submissions"
)


def _extract_v2_score(submission: Mapping[str, Any]) -> Optional[float]:
    summ = submission.get("summary")
    if not isinstance(summ, Mapping):
        return None
    for key in ("overall_pass_1", "pass_1", "mean_pass_1", "overall_score", "score", "pass_rate", "observed_score"):
        val = summ.get(key)
        if isinstance(val, (int, float)):
            fval = float(val)
            return round(fval * 100.0, 2) if fval <= 1.05 else round(fval, 2)
    for nested in summ.values():
        if isinstance(nested, Mapping):
            for key in ("pass_1", "mean", "score", "rate"):
                val = nested.get(key)
                if isinstance(val, (int, float)):
                    fval = float(val)
                    return round(fval * 100.0, 2) if fval <= 1.05 else round(fval, 2)
    return None


def _norm_pct(raw: Any) -> Optional[float]:
    if not isinstance(raw, (int, float)):
        return None
    v = float(raw)
    if v < 0.0:
        return None
    return round(v * 100.0, 2) if v <= 1.05 else round(v, 2)


def _extract_v1_scores(obj: Mapping[str, Any]) -> tuple[Optional[float], Optional[float]]:
    res = obj.get("results")
    if not isinstance(res, Mapping):
        return None, None
    core_vals: list[float] = []
    for dom in ("airline", "retail", "telecom"):
        d_obj = res.get(dom)
        if isinstance(d_obj, Mapping):
            v = _norm_pct(d_obj.get("pass_1"))
            if v is not None:
                core_vals.append(v)
    core_avg = round(sum(core_vals) / len(core_vals), 2) if core_vals else None

    bk_obj = res.get("banking_knowledge")
    bk_val = _norm_pct(bk_obj.get("pass_1")) if isinstance(bk_obj, Mapping) else None
    return core_avg, bk_val


def _extract_v1_pass_k(obj: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Extract normalized ``pass_1..pass_4`` percentages per domain from a τ-bench submission."""
    res = obj.get("results")
    if not isinstance(res, Mapping):
        return {}
    out: dict[str, dict[str, float]] = {}
    for dom in ("airline", "retail", "telecom", "banking_knowledge"):
        d_obj = res.get(dom)
        if not isinstance(d_obj, Mapping):
            continue
        dom_vals: dict[str, float] = {}
        for k in ("pass_1", "pass_2", "pass_3", "pass_4"):
            v = _norm_pct(d_obj.get(k))
            if v is not None:
                dom_vals[k] = v
        if dom_vals:
            out[dom] = dom_vals
    return out


def _summarize_paired_pass_k(
    pairs: Sequence[tuple[float, Optional[float], float]],
) -> Optional[dict[str, Any]]:
    """Summarize anonymized paired ``(pass_1, pass_3, pass_4)`` consistency decay."""
    if not pairs:
        return None
    sorted_pairs = sorted(pairs, key=lambda x: (-x[0], -x[2]))
    best_p1, best_p3, best_p4 = sorted_pairs[0]
    p1_vals = [x[0] for x in sorted_pairs]
    p3_vals = [x[1] for x in sorted_pairs if x[1] is not None]
    p4_vals = [x[2] for x in sorted_pairs]
    drops = [round(x[0] - x[2], 2) for x in sorted_pairs]
    ge70 = [x for x in sorted_pairs if x[0] >= 70.0]
    return {
        "paired_submissions_count": len(sorted_pairs),
        "best_pass_1": round(best_p1, 2),
        "best_pass_3": round(best_p3, 2) if best_p3 is not None else None,
        "best_pass_4": round(best_p4, 2),
        "best_drop_pp": round(best_p1 - best_p4, 2),
        "median_pass_1": round(statistics.median(p1_vals), 2),
        "median_pass_3": round(statistics.median(p3_vals), 2) if p3_vals else None,
        "median_pass_4": round(statistics.median(p4_vals), 2),
        "median_drop_pp": round(statistics.median(drops), 2),
        "ge70_pass_1_count": len(ge70),
        "ge70_median_pass_1": round(statistics.median([x[0] for x in ge70]), 2) if ge70 else None,
        "ge70_median_pass_4": round(statistics.median([x[2] for x in ge70]), 2) if ge70 else None,
        "ge70_below_70_at_pass_4_count": sum(1 for x in ge70 if x[2] < 70.0),
    }


def parse_tau_voice_leaderboard_json(
    raw_obj: Mapping[str, Any],
) -> dict[str, list[tuple[Optional[str], float]]]:
    """Parse ``https://taubench.com/voice-leaderboard.json`` (6-lang Voice v2 + Banking + Intake)."""
    out: dict[str, list[tuple[Optional[str], float]]] = {
        "tau_voice_v2": [],
        "tau_voice_v2_banking_knowledge": [],
        "tau_voice_v2_banking_en": [],
        "tau_voice_v2_domain": [],
    }
    rows = raw_obj.get("rows") if isinstance(raw_obj.get("rows"), list) else []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        row_date = parse_iso_date(meta.get("submission_date")) or parse_iso_date(row.get("dir"))
        sub = row.get("submission") if isinstance(row.get("submission"), Mapping) else {}
        summ = sub.get("summary") if isinstance(sub.get("summary"), Mapping) else {}
        core_sc = _norm_pct(summ.get("score") if summ.get("score") is not None else summ.get("observed_score"))
        if core_sc is not None:
            out["tau_voice_v2"].append((row_date, core_sc))

        extras = row.get("extras") if isinstance(row.get("extras"), Mapping) else {}
        bk = extras.get("banking_knowledge")
        if isinstance(bk, Mapping):
            bk_meta = bk.get("metadata") if isinstance(bk.get("metadata"), Mapping) else {}
            bk_date = parse_iso_date(bk_meta.get("submission_date")) or row_date
            bk_sub = bk.get("submission") if isinstance(bk.get("submission"), Mapping) else bk
            bk_summ = bk_sub.get("summary") if isinstance(bk_sub.get("summary"), Mapping) else {}
            bk_sc = _norm_pct(
                bk_summ.get("score") if bk_summ.get("score") is not None else bk_summ.get("observed_score")
            )
            if bk_sc is not None:
                out["tau_voice_v2_banking_knowledge"].append((bk_date, bk_sc))
            by_lang = bk_summ.get("by_language") if isinstance(bk_summ.get("by_language"), Mapping) else {}
            en_obj = by_lang.get("en") if isinstance(by_lang.get("en"), Mapping) else {}
            en_sc = _norm_pct(en_obj.get("score") if en_obj.get("score") is not None else en_obj.get("observed_score"))
            if en_sc is not None:
                out["tau_voice_v2_banking_en"].append((bk_date, en_sc))

        intake = extras.get("intake")
        if isinstance(intake, Mapping):
            in_meta = intake.get("metadata") if isinstance(intake.get("metadata"), Mapping) else {}
            in_date = parse_iso_date(in_meta.get("submission_date")) or row_date
            in_sub = intake.get("submission") if isinstance(intake.get("submission"), Mapping) else intake
            in_summ = in_sub.get("summary") if isinstance(in_sub.get("summary"), Mapping) else {}
            in_sc = _norm_pct(
                in_summ.get("score") if in_summ.get("score") is not None else in_summ.get("observed_score")
            )
            if in_sc is not None:
                out["tau_voice_v2_domain"].append((in_date, in_sc))

    return out


def parse_tau_submissions(
    records_by_track: Mapping[str, Sequence[tuple[str, Mapping[str, Any]]]],
    *,
    voice_v2_leaderboard: Optional[Mapping[str, Any]] = None,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse Sierra τ-bench per-track submission JSONs + Voice v2 leaderboard into anonymized tracks."""
    as_of = today_iso(snapshot_date)

    # Collect dated points for each analytical sub-benchmark
    series: dict[str, list[tuple[Optional[str], float]]] = {
        "tau2_core_text": [],
        "tau3_banking_knowledge": [],
        "tau3_banking_single_model": [],
        "tau_voice_v1": [],
        "tau_voice_banking_knowledge": [],
        "tau_voice_v2": [],
        "tau_voice_v2_banking_knowledge": [],
        "tau_voice_v2_domain": [],
    }
    voice_v2_banking_en_pts: list[tuple[Optional[str], float]] = []
    # Paired (pass_1, pass_3, pass_4) records for multi-trial consistency decay analysis
    core_3dom_pairs: list[tuple[float, Optional[float], float]] = []
    domain_pairs: dict[str, list[tuple[float, Optional[float], float]]] = {
        "airline": [],
        "retail": [],
        "telecom": [],
        "banking_knowledge": [],
    }
    voice_pass_k_pairs: list[tuple[float, Optional[float], float]] = []
    parsed_submissions_total = 0

    for track_name, items in records_by_track.items():
        for sid, payload in items:
            if not isinstance(payload, Mapping):
                continue
            parsed_submissions_total += 1
            if "voice_v2" in track_name:
                meta = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
                sub = payload.get("submission") if isinstance(payload.get("submission"), Mapping) else payload
                dt = parse_iso_date(meta.get("submission_date")) or parse_iso_date(sid)
                sc = _extract_v2_score(sub)
                if sc is not None:
                    target = "tau_voice_v2_domain" if "domain" in track_name else "tau_voice_v2"
                    series[target].append((dt, sc))
                continue

            dt = parse_iso_date(payload.get("submission_date")) or parse_iso_date(sid)
            core_avg, bk = _extract_v1_scores(payload)
            pass_k_map = _extract_v1_pass_k(payload)
            sub_type = str(payload.get("submission_type") or "standard").strip().lower()
            if track_name == "voice_submissions":
                if core_avg is not None:
                    series["tau_voice_v1"].append((dt, core_avg))
                if bk is not None:
                    series["tau_voice_banking_knowledge"].append((dt, bk))
                for dom_vals in pass_k_map.values():
                    if "pass_1" in dom_vals and "pass_4" in dom_vals:
                        voice_pass_k_pairs.append((dom_vals["pass_1"], dom_vals.get("pass_3"), dom_vals["pass_4"]))
            elif track_name in ("submissions", "legacy_submissions"):
                if core_avg is not None:
                    series["tau2_core_text"].append((dt, core_avg))
                if bk is not None:
                    series["tau3_banking_knowledge"].append((dt, bk))
                    if sub_type != "custom":
                        series["tau3_banking_single_model"].append((dt, bk))
                for dom, dom_vals in pass_k_map.items():
                    if dom in domain_pairs and "pass_1" in dom_vals and "pass_4" in dom_vals:
                        if dom == "banking_knowledge" and sub_type == "custom":
                            continue
                        domain_pairs[dom].append((dom_vals["pass_1"], dom_vals.get("pass_3"), dom_vals["pass_4"]))
                if all(
                    dom in pass_k_map and "pass_1" in pass_k_map[dom] and "pass_4" in pass_k_map[dom]
                    for dom in ("airline", "retail", "telecom")
                ):
                    p1_avg = round(sum(pass_k_map[d]["pass_1"] for d in ("airline", "retail", "telecom")) / 3.0, 2)
                    p4_avg = round(sum(pass_k_map[d]["pass_4"] for d in ("airline", "retail", "telecom")) / 3.0, 2)
                    p3_avg = (
                        round(sum(pass_k_map[d]["pass_3"] for d in ("airline", "retail", "telecom")) / 3.0, 2)
                        if all("pass_3" in pass_k_map[d] for d in ("airline", "retail", "telecom"))
                        else None
                    )
                    core_3dom_pairs.append((p1_avg, p3_avg, p4_avg))

    # Merge official voice-leaderboard.json (Voice v2 6-language Core / Banking / Intake)
    if isinstance(voice_v2_leaderboard, Mapping):
        v2_parsed = parse_tau_voice_leaderboard_json(voice_v2_leaderboard)
        v2_rows = voice_v2_leaderboard.get("rows")
        if isinstance(v2_rows, list):
            parsed_submissions_total += len(v2_rows)
        for key in ("tau_voice_v2", "tau_voice_v2_banking_knowledge", "tau_voice_v2_domain"):
            if v2_parsed.get(key):
                series[key] = list(v2_parsed[key])
        voice_v2_banking_en_pts = list(v2_parsed.get("tau_voice_v2_banking_en") or [])

    consistency_decay: dict[str, Any] = {
        "tau2_core_text": _summarize_paired_pass_k(core_3dom_pairs),
        "tau2_retail": _summarize_paired_pass_k(domain_pairs["retail"]),
        "tau2_airline": _summarize_paired_pass_k(domain_pairs["airline"]),
        "tau2_telecom": _summarize_paired_pass_k(domain_pairs["telecom"]),
        "tau3_banking_knowledge": _summarize_paired_pass_k(domain_pairs["banking_knowledge"]),
        "voice_pass_k_available": bool(voice_pass_k_pairs),
    }

    voice_v2_bk_en_peak = (
        round(max(s for _, s in voice_v2_banking_en_pts), 2) if voice_v2_banking_en_pts else None
    )

    track_specs = (
        {
            "id": "tau2_core_text",
            "name": "τ²-bench Core (Text)",
            "label_zh": "τ² 文本核心三域",
            "label_en": "τ² Core Text",
            "modality": "text",
            "window_role": "saturated_baseline",
        },
        {
            "id": "tau3_banking_knowledge",
            "name": "τ³ Banking Knowledge",
            "label_zh": "τ³ 银行知识检索（含定制系统）",
            "label_en": "τ³ Banking Knowledge (All)",
            "modality": "text",
            "window_role": "climbing_new_window",
        },
        {
            "id": "tau3_banking_single_model",
            "name": "τ³-Banking (Single-Model)",
            "label_zh": "τ³-Banking 单模型",
            "label_en": "τ³-Banking (Single-Model)",
            "modality": "text",
            "window_role": "climbing_new_window",
        },
        {
            "id": "tau_voice_v1",
            "name": "τ-Voice v1 Core",
            "label_zh": "τ-Voice v1 语音核心",
            "label_en": "τ-Voice v1 Core",
            "modality": "voice",
            "window_role": "saturated_baseline",
        },
        {
            "id": "tau_voice_banking_knowledge",
            "name": "τ-Voice Banking Knowledge",
            "label_zh": "τ-Voice v1 语音银行知识",
            "label_en": "τ-Voice v1 Banking Knowledge",
            "modality": "voice",
            "window_role": "low_saturation_new_window",
        },
        {
            "id": "tau_voice_v2",
            "name": "τ-Voice v2 Core",
            "label_zh": "τ-Voice v2 语音核心（6 语种）",
            "label_en": "τ-Voice v2 Core (6-Lang)",
            "modality": "voice",
            "window_role": "saturated_baseline",
        },
        {
            "id": "tau_voice_v2_banking_knowledge",
            "name": "τ-Voice v2 Banking Knowledge",
            "label_zh": "τ-Voice v2 语音银行知识（6 语种）",
            "label_en": "τ-Voice v2 Banking Knowledge",
            "modality": "voice",
            "window_role": "climbing_new_window",
        },
        {
            "id": "tau_voice_v2_domain",
            "name": "τ-Voice v2 Entity Domain",
            "label_zh": "τ-Voice v2 专域实体",
            "label_en": "τ-Voice v2 Entity Domain",
            "modality": "voice",
            "window_role": "climbing_new_window",
        },
    )

    tracks_out: list[dict[str, Any]] = []
    for spec in track_specs:
        pts = series[spec["id"]]
        if not pts:
            continue
        traj = compute_frontier_trajectory(
            pts, snapshot_date=as_of, window_days=91, is_percentage=True
        )
        quad = classify_saturation_quadrant(traj["peak_sota"])
        track_decay = None
        if spec["id"] == "tau2_core_text":
            track_decay = consistency_decay.get("tau2_core_text")
        elif spec["id"] in ("tau3_banking_knowledge", "tau3_banking_single_model"):
            track_decay = consistency_decay.get("tau3_banking_knowledge")
        t_rec: dict[str, Any] = {
            "id": spec["id"],
            "name": spec["name"],
            "label_zh": spec["label_zh"],
            "label_en": spec["label_en"],
            "modality": spec["modality"],
            "window_role": spec["window_role"],
            "is_saturated": quad == "near_saturated",
            "is_low_saturation_window": quad == "low_saturation",
            "quadrant": quad,
            "n_submissions": len(pts),
            "n_dated_points": traj["n_dated_points"],
            "earliest_date": traj["earliest_date"],
            "latest_date": traj["latest_date"],
            "peak_sota": traj["peak_sota"],
            "peak_date": traj["peak_date"],
            "days_50_to_70": traj["days_50_to_70"],
            "months_50_to_70": traj["months_50_to_70"],
            "sota_3m_ago": traj["sota_3m_ago"],
            "slope_3m_pp": traj["slope_3m"],
            "consistency_decay": track_decay,
            "frontier_points": traj["frontier_points"],
        }
        if spec["id"] == "tau_voice_v2_banking_knowledge" and voice_v2_bk_en_peak is not None:
            t_rec["en_peak_sota"] = voice_v2_bk_en_peak
            pk_f = float(traj["peak_sota"]) + 1e-9
            en_f = float(voice_v2_bk_en_peak) + 1e-9
            t_rec["note_zh"] = f"6 语种 {pk_f:.1f}% · 英文单语 {en_f:.1f}%"
            t_rec["note_en"] = f"6-lang {pk_f:.1f}% · EN {en_f:.1f}%"
        tracks_out.append(t_rec)

    by_id = {t["id"]: t for t in tracks_out}
    # Attach custom-system cross-reference note onto single-model tau3 banking
    if "tau3_banking_single_model" in by_id and "tau3_banking_knowledge" in by_id:
        all_s = by_id["tau3_banking_knowledge"].get("peak_sota")
        sm_s = by_id["tau3_banking_single_model"].get("peak_sota")
        if all_s is not None and sm_s is not None and all_s > sm_s + 0.5:
            by_id["tau3_banking_single_model"]["custom_system_peak_sota"] = all_s
            sm_f = float(sm_s) + 1e-9
            all_f = float(all_s) + 1e-9
            by_id["tau3_banking_single_model"]["note_zh"] = f"单模型 {sm_f:.1f}%（定制系统 {all_f:.1f}% 已破 70%）"
            by_id["tau3_banking_single_model"]["note_en"] = f"Single-model {sm_f:.1f}% (Custom system {all_f:.1f}% >70%)"

    latest_dates = [t["latest_date"] for t in tracks_out if t.get("latest_date")]
    payload = {
        "status": "ok" if tracks_out else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "tau_bench",
        "source_attribution": TAU_ATTRIBUTION,
        "license": TAU_LICENSE,
        "source_url": TAU_PUBLIC_URL,
        "voice_leaderboard_url": DEFAULT_TAU_VOICE_LEADERBOARD_URL,
        "latest_eval_date": max(latest_dates) if latest_dates else as_of,
        "parsed_submissions_total": parsed_submissions_total,
        "tracks": tracks_out,
        "consistency_decay": consistency_decay,
        "contrast_summary": {
            "saturated_tracks": [t["id"] for t in tracks_out if t["is_saturated"]],
            "low_saturation_tracks": [t["id"] for t in tracks_out if t["is_low_saturation_window"]],
            "tau2_core_sota": by_id.get("tau2_core_text", {}).get("peak_sota"),
            "tau3_banking_sota": by_id.get("tau3_banking_knowledge", {}).get("peak_sota"),
            "tau3_banking_single_model_sota": by_id.get("tau3_banking_single_model", {}).get("peak_sota"),
            "tau3_banking_single_model_pass_4": (consistency_decay.get("tau3_banking_knowledge") or {}).get("best_pass_4"),
            "tau3_banking_months_50_to_70": by_id.get("tau3_banking_knowledge", {}).get("months_50_to_70"),
            "tau3_banking_slope_3m_pp": by_id.get("tau3_banking_knowledge", {}).get("slope_3m_pp"),
            "tau_voice_v1_sota": by_id.get("tau_voice_v1", {}).get("peak_sota"),
            "tau_voice_v1_months_50_to_70": by_id.get("tau_voice_v1", {}).get("months_50_to_70"),
            "tau_voice_banking_sota": by_id.get("tau_voice_banking_knowledge", {}).get("peak_sota"),
            "tau_voice_v2_banking_sota": by_id.get("tau_voice_v2_banking_knowledge", {}).get("peak_sota"),
            "tau_voice_v2_banking_en_sota": voice_v2_bk_en_peak,
        },
    }
    assert_payload_sanitized(payload, context="tau_bench summary")
    return payload


class TauBenchScraper:
    """Async collector for Sierra τ-bench S3 submissions with GitHub mirror & cache fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        http_client: Optional[AsyncHTTPClient] = None,
        cache_path: Optional[Path] = None,
    ):
        cfg = (config or {}).get("benchmark_saturation", {}) or {}
        tau_cfg = cfg.get("tau_bench", {}) or {}
        self.s3_base_url = str(tau_cfg.get("s3_base_url") or DEFAULT_TAU_S3_BASE).rstrip("/")
        self.gh_base_url = str(tau_cfg.get("github_base_url") or DEFAULT_TAU_GH_BASE).rstrip("/")
        self.voice_leaderboard_url = str(
            tau_cfg.get("voice_leaderboard_url") or DEFAULT_TAU_VOICE_LEADERBOARD_URL
        )
        self.max_concurrency = int(tau_cfg.get("max_concurrency") or 12)
        self.user_agent = str(tau_cfg.get("user_agent") or DEFAULT_BENCHMARK_UA)
        self._http = http_client
        self._owns_http = http_client is None
        out_dir = Path((config or {}).get("report", {}).get("output_dir", "data"))
        self.cache_path = Path(cache_path) if cache_path else out_dir / "cache" / "tau_bench_last_ok.json"

    def _fallback(self, reason: str, as_of: str) -> dict[str, Any]:
        cached = load_json_cache(
            self.cache_path,
            required_key="tracks",
            reason=reason,
            snapshot_date=as_of,
        )
        if cached is not None:
            return cached
        return {
            "status": "unavailable",
            "is_stale_fallback": False,
            "degrade_reason": reason,
            "snapshot_date": as_of,
            "source_id": "tau_bench",
            "source_attribution": TAU_ATTRIBUTION,
            "source_url": TAU_PUBLIC_URL,
            "latest_eval_date": None,
            "parsed_submissions_total": 0,
            "tracks": [],
            "consistency_decay": {},
            "contrast_summary": {},
        }

    async def fetch(self, snapshot_date: Optional[str] = None) -> dict[str, Any]:
        as_of = today_iso(snapshot_date)
        client = self._http or AsyncHTTPClient()
        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        try:
            manifest = await client.get_json(f"{self.s3_base_url}/manifest.json", headers=headers)
            if not isinstance(manifest, Mapping):
                manifest = await client.get_json(f"{self.gh_base_url}/manifest.json", headers=headers)
            if not isinstance(manifest, Mapping):
                logger.warning("Sierra τ-bench manifest fetch failed; using fallback")
                return self._fallback("empty_response_or_http_error", as_of)

            sem = asyncio.Semaphore(max(1, self.max_concurrency))

            async def _fetch_one(track: str, sid: str) -> tuple[str, str, Optional[Mapping[str, Any]]]:
                async with sem:
                    if "voice_v2" in track:
                        sub = await client.get_json(
                            f"{self.s3_base_url}/{sid}/benchmark-submission.json", headers=headers
                        )
                        if isinstance(sub, Mapping):
                            meta = await client.get_json(
                                f"{self.s3_base_url}/{sid}/benchmark-metadata.json", headers=headers
                            )
                            return track, sid, {
                                "submission": sub,
                                "metadata": meta if isinstance(meta, Mapping) else {},
                            }
                        return track, sid, None

                    obj = await client.get_json(
                        f"{self.s3_base_url}/{sid}/submission.json", headers=headers
                    )
                    if isinstance(obj, Mapping):
                        return track, sid, obj
                    obj_gh = await client.get_json(
                        f"{self.gh_base_url}/{sid}/submission.json", headers=headers
                    )
                    if isinstance(obj_gh, Mapping):
                        return track, sid, obj_gh
                    return track, sid, None

            coros = []
            for track, ids in manifest.items():
                if isinstance(ids, list):
                    for sid in ids:
                        if isinstance(sid, str) and sid.strip():
                            coros.append(_fetch_one(str(track), sid.strip()))

            results = await asyncio.gather(*coros, return_exceptions=True)
            records_by_track: dict[str, list[tuple[str, Mapping[str, Any]]]] = {}
            for item in results:
                if isinstance(item, Exception):
                    continue
                track, sid, obj = item
                if obj is not None:
                    records_by_track.setdefault(track, []).append((sid, obj))

            voice_v2_lb = await client.get_json(self.voice_leaderboard_url, headers=headers)
            if not records_by_track and not isinstance(voice_v2_lb, Mapping):
                return self._fallback("no_submissions_parsed", as_of)

            parsed = parse_tau_submissions(
                records_by_track,
                voice_v2_leaderboard=voice_v2_lb if isinstance(voice_v2_lb, Mapping) else None,
                snapshot_date=as_of,
            )
            stamp_source_fetch_success(parsed, as_of)
            if parsed.get("status") == "ok":
                save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("Sierra τ-bench fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
