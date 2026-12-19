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
    today_iso,
)
from utils.async_http import AsyncHTTPClient
from utils.logging_config import get_logger

logger = get_logger("benchmarks.tau_bench")

TAU_ATTRIBUTION = "Sierra τ-bench Public Submissions (S3)"
TAU_PUBLIC_URL = "https://taubench.com/"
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


def _extract_v1_scores(obj: Mapping[str, Any]) -> tuple[Optional[float], Optional[float]]:
    res = obj.get("results")
    if not isinstance(res, Mapping):
        return None, None
    core_vals: list[float] = []
    for dom in ("airline", "retail", "telecom"):
        d_obj = res.get(dom)
        if isinstance(d_obj, Mapping) and isinstance(d_obj.get("pass_1"), (int, float)):
            v = float(d_obj["pass_1"])
            core_vals.append(v * 100.0 if v <= 1.05 else v)
    core_avg = round(sum(core_vals) / len(core_vals), 2) if core_vals else None

    bk_obj = res.get("banking_knowledge")
    bk_val: Optional[float] = None
    if isinstance(bk_obj, Mapping) and isinstance(bk_obj.get("pass_1"), (int, float)):
        v = float(bk_obj["pass_1"])
        bk_val = round(v * 100.0, 2) if v <= 1.05 else round(v, 2)
    return core_avg, bk_val


def parse_tau_submissions(
    records_by_track: Mapping[str, Sequence[tuple[str, Mapping[str, Any]]]],
    *,
    snapshot_date: Optional[str] = None,
) -> dict[str, Any]:
    """Parse Sierra τ-bench per-track submission JSONs into anonymized tracks & contrast summary."""
    as_of = today_iso(snapshot_date)

    # Collect dated points for each analytical sub-benchmark
    series: dict[str, list[tuple[Optional[str], float]]] = {
        "tau2_core_text": [],
        "tau3_banking_knowledge": [],
        "tau_voice_v1": [],
        "tau_voice_banking_knowledge": [],
        "tau_voice_v2": [],
        "tau_voice_v2_domain": [],
    }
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
            if track_name == "voice_submissions":
                if core_avg is not None:
                    series["tau_voice_v1"].append((dt, core_avg))
                if bk is not None:
                    series["tau_voice_banking_knowledge"].append((dt, bk))
            elif track_name in ("submissions", "legacy_submissions"):
                if core_avg is not None:
                    series["tau2_core_text"].append((dt, core_avg))
                if bk is not None:
                    series["tau3_banking_knowledge"].append((dt, bk))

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
            "label_zh": "τ³ 银行知识检索",
            "label_en": "τ³ Banking Knowledge",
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
            "label_zh": "τ-Voice 语音银行知识",
            "label_en": "τ-Voice Banking Knowledge",
            "modality": "voice",
            "window_role": "low_saturation_new_window",
        },
        {
            "id": "tau_voice_v2",
            "name": "τ-Voice v2 Core",
            "label_zh": "τ-Voice v2 语音核心",
            "label_en": "τ-Voice v2 Core",
            "modality": "voice",
            "window_role": "saturated_baseline",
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
        tracks_out.append(
            {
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
                "days_50_to_80": traj["days_50_to_80"],
                "months_50_to_80": traj["months_50_to_80"],
                "days_50_to_85": traj["days_50_to_85"],
                "months_50_to_85": traj["months_50_to_85"],
                "sota_3m_ago": traj["sota_3m_ago"],
                "slope_3m_pp": traj["slope_3m"],
                "frontier_points": traj["frontier_points"],
            }
        )

    by_id = {t["id"]: t for t in tracks_out}
    latest_dates = [t["latest_date"] for t in tracks_out if t.get("latest_date")]
    payload = {
        "status": "ok" if tracks_out else "unavailable",
        "is_stale_fallback": False,
        "degrade_reason": "",
        "snapshot_date": as_of,
        "source_id": "tau_bench",
        "source_attribution": TAU_ATTRIBUTION,
        "source_url": TAU_PUBLIC_URL,
        "latest_eval_date": max(latest_dates) if latest_dates else as_of,
        "parsed_submissions_total": parsed_submissions_total,
        "tracks": tracks_out,
        "contrast_summary": {
            "saturated_tracks": [t["id"] for t in tracks_out if t["is_saturated"]],
            "low_saturation_tracks": [t["id"] for t in tracks_out if t["is_low_saturation_window"]],
            "tau2_core_sota": by_id.get("tau2_core_text", {}).get("peak_sota"),
            "tau3_banking_sota": by_id.get("tau3_banking_knowledge", {}).get("peak_sota"),
            "tau3_banking_slope_3m_pp": by_id.get("tau3_banking_knowledge", {}).get("slope_3m_pp"),
            "tau_voice_v1_sota": by_id.get("tau_voice_v1", {}).get("peak_sota"),
            "tau_voice_v1_months_50_to_80": by_id.get("tau_voice_v1", {}).get("months_50_to_80"),
            "tau_voice_banking_sota": by_id.get("tau_voice_banking_knowledge", {}).get("peak_sota"),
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

            if not records_by_track:
                return self._fallback("no_submissions_parsed", as_of)

            parsed = parse_tau_submissions(records_by_track, snapshot_date=as_of)
            parsed["last_success_date"] = as_of
            save_json_cache(self.cache_path, parsed)
            return parsed
        except Exception as exc:
            logger.warning("Sierra τ-bench fetch/parse failed (%s); using fallback", exc)
            return self._fallback(str(exc), as_of)
        finally:
            if self._owns_http:
                await client.close()
