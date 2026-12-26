"""4PL logistic saturation forecast radar and recent snapshot change detection.

Pure-stdlib statistical module powering two additive top-level blocks in
``halflife_snapshot.json``:
  1. ``prediction_radar``: MAP-regularized 4-Parameter Logistic (4PL) S-curve
     extrapolation to the unified 70% saturation threshold with deterministic
     residual-bootstrap 95% confidence intervals and a near-70% watchlist.
     Refuses to fabricate forecasts when data points, time span, score gain,
     fit quality, asymptote height, or bootstrap identifiability are insufficient.
  2. ``recent_changes``: Unified recent benchmark movement strip combining
     direct snapshot-to-snapshot diffs (when ``previous_snapshot`` is available)
     and rolling 30-day frontier curve windows anchored at ``latest_eval_date``:
     recent SOTA jumps, newly saturated benchmarks (>= 70%), and added benchmarks.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta
import hashlib
import math
import random
import re
from typing import Any, Mapping, Optional, Sequence

SATURATION_THRESHOLD_PCT = 70.0
WATCHLIST_FLOOR_PCT = 55.0
WATCHLIST_NEAR_MONTHS = 12.0
MIN_FIT_POINTS = 5
MIN_SPAN_DAYS = 60
MIN_GAIN_PP = 5.0
MAX_STALE_DAYS = 365
MAX_HORIZON_MONTHS = 60.0
MIN_R_SQUARED = 0.70
MAX_RMSE_PP = 8.0
BOOTSTRAP_RUNS = 160
RECENT_WINDOW_DAYS = 30
SNAPSHOT_JUMP_MIN_PP = 0.5
CURVE_JUMP_MIN_PP = 1.0

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

FIT_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "fitted": ("4PL 已拟合", "4PL Fitted"),
    "insufficient_data": ("数据点不足", "Insufficient Data"),
    "insufficient_span": ("时间跨度不足", "Short Time Span"),
    "flat_trajectory": ("走势平缓·暂不外推", "Flat Trajectory"),
    "stale_series": ("长期未更新·暂不外推", "Stale Series"),
    "already_saturated": ("已达 70% 阈值", "Already ≥70%"),
    "poor_fit": ("拟合度不足·暂不外推", "Low Fit Quality"),
    "asymptote_below_threshold": ("拟合上限低于 70%", "Asymptote <70%"),
    "overdue_retest": ("已近预测时点·待复测", "Crossing Due · Retest"),
    "horizon_exceeded": ("超 60 个月·暂不外推", "Horizon >60 mo"),
    "ci_unbounded": ("不确定性过大·暂不外推", "CI Unbounded"),
    "fit_failed": ("无法拟合", "Fit Unavailable"),
}


def _parse_iso_date(raw: Any) -> Optional[date]:
    s = str(raw or "").strip()
    if not s:
        return None
    if len(s) >= 10:
        try:
            return date.fromisoformat(s[:10])
        except ValueError:
            pass
    if len(s) == 7 and s[4] == "-":
        try:
            yr = int(s[:4])
            mo = int(s[5:7])
            return date(yr, mo, calendar.monthrange(yr, mo)[1])
        except (ValueError, calendar.IllegalMonthError):
            return None
    return None


def _norm_key(raw: str) -> str:
    return _NON_ALNUM_RE.sub("", str(raw or "").strip().lower())


def _eval_4pl(t: float, lower: float, upper: float, slope_k: float, midpoint: float) -> float:
    z = max(-60.0, min(60.0, -slope_k * (t - midpoint)))
    return lower + (upper - lower) / (1.0 + math.exp(z))


def _solve_4x4(mat: list[list[float]], rhs: list[float]) -> Optional[list[float]]:
    aug = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        diag = aug[col][col]
        for j in range(col, 5):
            aug[col][j] /= diag
        for r in range(4):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, 5):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][4] for i in range(4)]


def _fit_4pl_map(
    ts: Sequence[float],
    ys: Sequence[float],
    *,
    prior_upper: float = 98.0,
    w_upper: float = 0.15,
    w_lower: float = 0.05,
    init_only: Optional[Sequence[float]] = None,
) -> tuple[list[float], float]:
    """Fit bounded MAP-regularized 4PL logistic curve via multi-start Levenberg-Marquardt.

    On monotonically rising pre-saturation SOTA frontiers, unregularized 4PL tends to
    collapse the upper asymptote U directly onto max(y). A weak Gaussian ceiling prior
    anchored near 98% (percentage accuracy ceiling) keeps U physically realistic while
    still allowing genuinely plateaued trajectories to pull U below 70%.
    """
    ymin = min(ys)
    ymax = max(ys)
    tmax = max(ts)
    lower_bound = (0.0, min(ymin, 45.0))
    upper_bound = (min(100.0, max(ymax + 1.0, 50.0)), 100.0)
    k_bound = (0.03, 3.0)
    tm_bound = (-18.0, tmax + 48.0)
    lower_prior = max(0.0, ymin * 0.5)

    def _clamp(params: Sequence[float]) -> list[float]:
        lo_val = max(lower_bound[0], min(lower_bound[1], float(params[0])))
        up_lo = min(upper_bound[1], max(upper_bound[0], lo_val + 10.0))
        up_val = max(up_lo, min(upper_bound[1], float(params[1])))
        k_val = max(k_bound[0], min(k_bound[1], float(params[2])))
        tm_val = max(tm_bound[0], min(tm_bound[1], float(params[3])))
        return [lo_val, up_val, k_val, tm_val]

    def _objective(params: Sequence[float]) -> tuple[float, float]:
        lo_v, up_v, k_v, tm_v = params
        sse = sum((y - _eval_4pl(t, lo_v, up_v, k_v, tm_v)) ** 2 for t, y in zip(ts, ys))
        reg = w_upper * (up_v - prior_upper) ** 2 + w_lower * (lo_v - lower_prior) ** 2
        return sse, sse + reg

    def _run_lm(start: Sequence[float], max_iter: int = 80) -> tuple[list[float], float, float]:
        params = _clamp(start)
        cur_sse, cur_obj = _objective(params)
        lam = 1e-2
        for _ in range(max_iter):
            lo_v, up_v, k_v, tm_v = params
            jtj = [[0.0] * 4 for _ in range(4)]
            jtr = [0.0] * 4
            for t, y in zip(ts, ys):
                z = max(-60.0, min(60.0, -k_v * (t - tm_v)))
                s = 1.0 / (1.0 + math.exp(z))
                resid = y - (lo_v + (up_v - lo_v) * s)
                ds = s * (1.0 - s)
                jac = (1.0 - s, s, (up_v - lo_v) * ds * (t - tm_v), -(up_v - lo_v) * ds * k_v)
                for a in range(4):
                    jtr[a] += jac[a] * resid
                    for b in range(4):
                        jtj[a][b] += jac[a] * jac[b]
            jtj[1][1] += w_upper
            jtr[1] += w_upper * (prior_upper - up_v)
            jtj[0][0] += w_lower
            jtr[0] += w_lower * (lower_prior - lo_v)

            damped = [
                [jtj[a][b] + (lam * (jtj[a][a] + 1e-6) if a == b else 0.0) for b in range(4)]
                for a in range(4)
            ]
            step = _solve_4x4(damped, jtr)
            if step is None:
                lam *= 10.0
                if lam > 1e8:
                    break
                continue
            cand = _clamp([params[i] + step[i] for i in range(4)])
            cand_sse, cand_obj = _objective(cand)
            if cand_obj < cur_obj - 1e-9:
                params = cand
                improved = cur_obj - cand_obj
                cur_sse, cur_obj = cand_sse, cand_obj
                lam = max(1e-6, lam * 0.3)
                if improved < 1e-7:
                    break
            else:
                lam *= 5.0
                if lam > 1e8:
                    break
        return params, cur_sse, cur_obj

    if init_only is not None:
        fitted, sse, _ = _run_lm(init_only, max_iter=40)
        return fitted, sse

    starts: list[list[float]] = []
    for l0 in (0.0, max(0.0, ymin - 2.0)):
        for u0 in (85.0, 95.0, 100.0):
            xs: list[float] = []
            logits: list[float] = []
            for t, y in zip(ts, ys):
                if l0 + 0.5 < y < u0 - 0.5:
                    xs.append(t)
                    logits.append(math.log((y - l0) / (u0 - y)))
            if len(xs) >= 2:
                mx = sum(xs) / len(xs)
                ml = sum(logits) / len(logits)
                denom = sum((x - mx) ** 2 for x in xs)
                if denom > 1e-9:
                    k_est = max(0.05, min(2.0, sum((x - mx) * (lv - ml) for x, lv in zip(xs, logits)) / denom))
                    starts.append([l0, u0, k_est, mx - ml / k_est])
            starts.append([l0, u0, 0.25, tmax * 0.7])

    best_params: Optional[list[float]] = None
    best_sse = float("inf")
    best_obj = float("inf")
    for st in starts:
        p, sse, obj = _run_lm(st)
        if obj < best_obj:
            best_params, best_sse, best_obj = p, sse, obj

    assert best_params is not None
    return best_params, best_sse


def _solve_threshold_time(params: Sequence[float], threshold_pct: float = SATURATION_THRESHOLD_PCT) -> Optional[float]:
    lo_v, up_v, k_v, tm_v = params
    if up_v <= threshold_pct + 0.5 or lo_v >= threshold_pct or k_v <= 0.0:
        return None
    ratio = (up_v - threshold_pct) / (threshold_pct - lo_v)
    if ratio <= 0.0:
        return None
    return tm_v - math.log(ratio) / k_v


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Empty sequence for percentile")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo_i = int(math.floor(idx))
    hi_i = int(math.ceil(idx))
    if lo_i == hi_i:
        return float(sorted_vals[lo_i])
    frac = idx - lo_i
    return float(sorted_vals[lo_i]) * (1.0 - frac) + float(sorted_vals[hi_i]) * frac


def _clean_frontier_points(points: Any) -> list[tuple[date, float]]:
    """Deduplicate dated [date, score] pairs by ISO date, keeping max score per date."""
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
        return []
    by_date: dict[date, float] = {}
    for row in points:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            continue
        d = _parse_iso_date(row[0])
        if d is None:
            continue
        try:
            s = float(row[1])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(s) or s < 0.0 or s > 100.5:
            continue
        s_clamped = min(100.0, s)
        if d not in by_date or s_clamped > by_date[d]:
            by_date[d] = s_clamped
    return sorted(by_date.items(), key=lambda x: x[0])


def fit_4pl_saturation_curve(
    points: Any,
    *,
    threshold_pct: float = SATURATION_THRESHOLD_PCT,
    reference_date: Optional[str] = None,
    latest_eval_date: Optional[str] = None,
    current_sota_pct: Optional[float] = None,
    seed_key: str = "",
    min_points: int = MIN_FIT_POINTS,
    min_span_days: int = MIN_SPAN_DAYS,
    min_gain_pp: float = MIN_GAIN_PP,
    max_stale_days: int = MAX_STALE_DAYS,
    max_horizon_months: float = MAX_HORIZON_MONTHS,
    bootstrap_runs: int = BOOTSTRAP_RUNS,
) -> dict[str, Any]:
    """Fit 4PL S-curve to a benchmark's SOTA frontier and estimate 70% crossing + 95% CI.

    Returns explicit ``null`` predictions and structured ``fit_status`` whenever data
    are insufficient, stale, flat, poorly fitted, or statistically unidentifiable.
    """
    cleaned = _clean_frontier_points(points)
    n_observed = len(cleaned)
    span_days = (cleaned[-1][0] - cleaned[0][0]).days if n_observed >= 2 else 0
    obs_peak = max((s for _, s in cleaned), default=None)
    eff_peak = float(current_sota_pct) if current_sota_pct is not None else obs_peak

    def _unfitted(
        status: str,
        *,
        r_squared: Optional[float] = None,
        rmse_pp: Optional[float] = None,
        params: Optional[dict[str, float]] = None,
    ) -> dict[str, Any]:
        lbl_zh, lbl_en = FIT_STATUS_LABELS.get(status, ("无法拟合", "Fit Unavailable"))
        return {
            "fit_status": status,
            "status_label_zh": lbl_zh,
            "status_label_en": lbl_en,
            "n_points": n_observed,
            "span_days": span_days,
            "predicted_saturation_date": None,
            "months_to_70": None,
            "ci_95_months": [None, None],
            "ci_95_dates": [None, None],
            "r_squared": r_squared,
            "rmse_pp": rmse_pp,
            "params": params,
        }

    if eff_peak is not None and eff_peak >= threshold_pct:
        return _unfitted("already_saturated")
    if n_observed < min_points:
        return _unfitted("insufficient_data")
    if span_days < min_span_days:
        return _unfitted("insufficient_span")

    ys_obs = [s for _, s in cleaned]
    if (max(ys_obs) - min(ys_obs)) < min_gain_pp:
        return _unfitted("flat_trajectory")

    parsed_ref = _parse_iso_date(reference_date) or cleaned[-1][0]
    parsed_latest = _parse_iso_date(latest_eval_date)
    latest_obs_date = max(cleaned[-1][0], parsed_latest) if parsed_latest else cleaned[-1][0]
    if (parsed_ref - latest_obs_date).days > max_stale_days:
        return _unfitted("stale_series")

    # Append right-censored ceiling anchor (latest_eval_date, peak_sota) when the feed
    # continued evaluating without beating the prior record for >= 14 days, preventing
    # false runaway extrapolation on recently stalled benchmarks.
    fit_series = list(cleaned)
    if (
        parsed_latest is not None
        and parsed_latest <= parsed_ref
        and (parsed_latest - cleaned[-1][0]).days >= 14
        and eff_peak is not None
        and eff_peak >= cleaned[-1][1] - 0.1
    ):
        fit_series.append((parsed_latest, max(eff_peak, cleaned[-1][1])))

    d0 = fit_series[0][0]
    ts = [(d - d0).days / 30.44 for d, _ in fit_series]
    ys = [s for _, s in fit_series]

    try:
        params, sse = _fit_4pl_map(ts, ys)
    except Exception:
        return _unfitted("fit_failed")

    mean_y = sum(ys) / len(ys)
    sst = sum((y - mean_y) ** 2 for y in ys)
    r_squared = round(1.0 - (sse / sst), 3) if sst > 1e-9 else 0.0
    rmse_pp = round(math.sqrt(sse / len(ys)), 2)
    params_out = {
        "lower_asymptote": round(params[0], 2),
        "upper_asymptote": round(params[1], 2),
        "slope_k": round(params[2], 3),
        "midpoint_months": round(params[3], 2),
    }

    if r_squared < MIN_R_SQUARED or rmse_pp > MAX_RMSE_PP:
        return _unfitted("poor_fit", r_squared=r_squared, rmse_pp=rmse_pp, params=params_out)

    t70 = _solve_threshold_time(params, threshold_pct=threshold_pct)
    if t70 is None:
        return _unfitted(
            "asymptote_below_threshold",
            r_squared=r_squared,
            rmse_pp=rmse_pp,
            params=params_out,
        )

    pred_date = d0 + timedelta(days=round(t70 * 30.44))
    months_rem = round((pred_date - parsed_ref).days / 30.44, 1)
    if pred_date < parsed_ref:
        return _unfitted(
            "overdue_retest",
            r_squared=r_squared,
            rmse_pp=rmse_pp,
            params=params_out,
        )
    if months_rem > max_horizon_months:
        return _unfitted(
            "horizon_exceeded",
            r_squared=r_squared,
            rmse_pp=rmse_pp,
            params=params_out,
        )

    # Deterministic residual/wild bootstrap for 95% confidence interval
    seed_int = int(hashlib.sha256(f"4pl:{seed_key}:{d0.isoformat()}".encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed_int)
    fitted_ys = [_eval_4pl(t, *params) for t in ts]
    residuals = [y - fy for y, fy in zip(ys, fitted_ys)]
    df_scale = math.sqrt(len(ys) / max(1, len(ys) - 4))
    t_ref = (parsed_ref - d0).days / 30.44
    boot_rems: list[float] = []
    boot_limit = max_horizon_months * 1.5
    runs = max(40, int(bootstrap_runs))
    for _ in range(runs):
        yb = [
            max(0.0, min(100.0, fy + rng.choice(residuals) * df_scale * rng.choice((-1.0, 1.0))))
            for fy in fitted_ys
        ]
        try:
            pb, _ = _fit_4pl_map(ts, yb, init_only=params)
        except Exception:
            continue
        tb = _solve_threshold_time(pb, threshold_pct=threshold_pct)
        if tb is not None:
            rem_b = tb - t_ref
            if -12.0 <= rem_b <= boot_limit:
                boot_rems.append(rem_b)

    cross_ratio = len(boot_rems) / float(runs)
    if cross_ratio < 0.50 or len(boot_rems) < 20:
        return _unfitted(
            "ci_unbounded",
            r_squared=r_squared,
            rmse_pp=rmse_pp,
            params=params_out,
        )

    boot_rems.sort()
    p_lo = _percentile(boot_rems, 0.025)
    p_hi = _percentile(boot_rems, 0.975)

    ci_lo = round(max(0.0, min(months_rem, p_lo)), 1)
    ci_lo_date = (parsed_ref + timedelta(days=round(ci_lo * 30.44))).isoformat()
    if cross_ratio >= 0.85 and p_hi <= max_horizon_months:
        ci_hi: Optional[float] = round(max(months_rem, p_hi), 1)
        ci_hi_date: Optional[str] = (parsed_ref + timedelta(days=round(ci_hi * 30.44))).isoformat()
    else:
        ci_hi = None
        ci_hi_date = None

    lbl_zh, lbl_en = FIT_STATUS_LABELS["fitted"]
    return {
        "fit_status": "fitted",
        "status_label_zh": lbl_zh,
        "status_label_en": lbl_en,
        "n_points": n_observed,
        "span_days": span_days,
        "predicted_saturation_date": pred_date.isoformat(),
        "months_to_70": months_rem,
        "ci_95_months": [ci_lo, ci_hi],
        "ci_95_dates": [ci_lo_date, ci_hi_date],
        "r_squared": r_squared,
        "rmse_pp": rmse_pp,
        "params": params_out,
    }


def _collect_frontier_series_index(
    *,
    epoch_data: Optional[Mapping[str, Any]] = None,
    swebench_data: Optional[Mapping[str, Any]] = None,
    eee_data: Optional[Mapping[str, Any]] = None,
    arc_prize_data: Optional[Mapping[str, Any]] = None,
    tau_bench_data: Optional[Mapping[str, Any]] = None,
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    """Index available dated ``frontier_points`` by canonical item id and normalized benchmark name."""
    by_id: dict[str, list[Any]] = {}
    by_name: dict[str, list[Any]] = {}

    def _register(item_id: str, name: str, pts: Any) -> None:
        if not isinstance(pts, list) or not pts:
            return
        if item_id and item_id not in by_id:
            by_id[item_id] = pts
        nk = _norm_key(name)
        if nk and (nk not in by_name or len(pts) > len(by_name[nk])):
            by_name[nk] = pts

    if isinstance(terminal_bench_data, Mapping):
        _register(
            "terminal_bench_rolling",
            str(terminal_bench_data.get("display_name") or "Terminal-Bench"),
            terminal_bench_data.get("frontier_points"),
        )
    if isinstance(kernelbench_data, Mapping):
        _register(
            "kernelbench_roofline",
            str(kernelbench_data.get("display_name") or "KernelBench (Roofline)"),
            kernelbench_data.get("frontier_points"),
        )
    if isinstance(cybergym_data, Mapping):
        for t in cybergym_data.get("tracks") or []:
            if isinstance(t, Mapping):
                _register(str(t.get("id") or ""), str(t.get("name") or ""), t.get("frontier_points"))
    if isinstance(eee_data, Mapping):
        for b in eee_data.get("benchmarks") or []:
            if isinstance(b, Mapping):
                _register(str(b.get("id") or ""), str(b.get("name") or ""), b.get("frontier_points"))
    if isinstance(arc_prize_data, Mapping):
        for g in arc_prize_data.get("generations") or []:
            if isinstance(g, Mapping):
                _register(str(g.get("id") or ""), str(g.get("name") or ""), g.get("frontier_points"))
    if isinstance(tau_bench_data, Mapping):
        for t in tau_bench_data.get("tracks") or []:
            if isinstance(t, Mapping):
                _register(str(t.get("id") or ""), str(t.get("name") or ""), t.get("frontier_points"))
    if isinstance(opencompass_vlm_data, Mapping):
        for b in opencompass_vlm_data.get("benchmarks") or []:
            if isinstance(b, Mapping):
                _register(str(b.get("id") or ""), str(b.get("name") or ""), b.get("frontier_points"))
    if isinstance(medhelm_data, Mapping):
        for b in medhelm_data.get("benchmarks") or []:
            if isinstance(b, Mapping):
                _register(str(b.get("id") or ""), str(b.get("name") or ""), b.get("frontier_points"))
    if isinstance(swebench_data, Mapping):
        _register("swebench_verified", "SWE-bench Verified", swebench_data.get("frontier_points"))
    if isinstance(epoch_data, Mapping):
        for item in epoch_data.get("frontier_extra_benchmarks") or []:
            if isinstance(item, Mapping):
                _register(str(item.get("id") or ""), str(item.get("name") or ""), item.get("frontier_points"))
        for item in epoch_data.get("edi_benchmarks") or []:
            if isinstance(item, Mapping):
                fname = str(item.get("file") or "").replace("_external.csv", "").replace(".csv", "")
                ep_id = f"epoch_{fname}" if fname else ""
                _register(ep_id, str(item.get("name") or ""), item.get("frontier_points"))
        for curve in epoch_data.get("representative_curves") or []:
            if isinstance(curve, Mapping):
                cid = str(curve.get("id") or "")
                _register(f"epoch_{cid}" if cid else "", str(curve.get("name") or ""), curve.get("points"))

    return by_id, by_name


def build_prediction_radar(
    *,
    saturation_quadrants: Mapping[str, Any],
    reference_date: str,
    epoch_data: Optional[Mapping[str, Any]] = None,
    swebench_data: Optional[Mapping[str, Any]] = None,
    eee_data: Optional[Mapping[str, Any]] = None,
    arc_prize_data: Optional[Mapping[str, Any]] = None,
    tau_bench_data: Optional[Mapping[str, Any]] = None,
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build 4PL saturation prediction radar & near-70% watchlist for active unsaturated suites.

    Strictly excludes saturated (>=70%), rolling-live (LiveBench 2.0), stale pending-retest
    (CL-bench / SciCode), and non-percentage feeds (METR Time Horizons / Elo).
    """
    pts_by_id, pts_by_name = _collect_frontier_series_index(
        epoch_data=epoch_data,
        swebench_data=swebench_data,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        tau_bench_data=tau_bench_data,
        terminal_bench_data=terminal_bench_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )

    forecasts: list[dict[str, Any]] = []
    for band in ("warning", "climbing", "low_saturation"):
        for item in saturation_quadrants.get(band) or []:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("metric_unit") or "pct") != "pct":
                continue
            if str(item.get("source_id") or "") == "metr_time_horizons":
                continue
            peak = item.get("peak_sota")
            if peak is None:
                continue
            peak_f = round(float(peak), 1)
            if peak_f >= SATURATION_THRESHOLD_PCT:
                continue

            item_id = str(item.get("id") or "")
            name = str(item.get("name") or "")
            series = pts_by_id.get(item_id) or pts_by_name.get(_norm_key(name)) or []

            fit = fit_4pl_saturation_curve(
                series,
                threshold_pct=SATURATION_THRESHOLD_PCT,
                reference_date=reference_date,
                latest_eval_date=item.get("latest_date"),
                current_sota_pct=peak_f,
                seed_key=item_id or name,
            )

            is_fitted = fit["fit_status"] == "fitted"
            in_watchlist = bool(
                peak_f >= WATCHLIST_FLOOR_PCT
                or (is_fitted and fit["months_to_70"] is not None and float(fit["months_to_70"]) <= WATCHLIST_NEAR_MONTHS)
            )

            forecasts.append(
                {
                    "id": item_id,
                    "name": name,
                    "source_id": str(item.get("source_id") or ""),
                    "source_label": str(item.get("source_label") or ""),
                    "track_zh": str(item.get("track_zh") or ""),
                    "track_en": str(item.get("track_en") or ""),
                    "quadrant": band,
                    "current_sota_pct": peak_f,
                    "gap_to_70_pp": round(max(0.0, SATURATION_THRESHOLD_PCT - peak_f), 1),
                    "latest_eval_date": item.get("latest_date"),
                    "edi_slope": item.get("edi_slope"),
                    "in_watchlist": in_watchlist,
                    **fit,
                }
            )

    forecasts.sort(
        key=lambda x: (
            0 if x["fit_status"] == "fitted" else 1,
            float(x["months_to_70"]) if x["months_to_70"] is not None else 9999.0,
            -float(x["current_sota_pct"]),
            x["name"],
        )
    )

    watchlist = [x for x in forecasts if x["in_watchlist"]]
    watchlist.sort(
        key=lambda x: (
            0 if x["fit_status"] == "fitted" else 1,
            float(x["months_to_70"]) if x["months_to_70"] is not None else 9999.0,
            -float(x["current_sota_pct"]),
            x["name"],
        )
    )

    fitted_items = [x for x in forecasts if x["fit_status"] == "fitted"]
    nearest: Optional[dict[str, Any]] = None
    if fitted_items:
        top = fitted_items[0]
        nearest = {
            "id": top["id"],
            "name": top["name"],
            "current_sota_pct": top["current_sota_pct"],
            "predicted_saturation_date": top["predicted_saturation_date"],
            "months_to_70": top["months_to_70"],
            "ci_95_months": list(top["ci_95_months"]),
            "ci_95_dates": list(top["ci_95_dates"]),
        }

    return {
        "model": "4pl_logistic",
        "threshold_pct": SATURATION_THRESHOLD_PCT,
        "watchlist_floor_pct": WATCHLIST_FLOOR_PCT,
        "reference_date": reference_date,
        "min_points_required": MIN_FIT_POINTS,
        "min_span_days": MIN_SPAN_DAYS,
        "max_horizon_months": MAX_HORIZON_MONTHS,
        "status": "ok" if forecasts else "insufficient_data",
        "summary": {
            "evaluated_count": len(forecasts),
            "fitted_count": len(fitted_items),
            "unfitted_count": len(forecasts) - len(fitted_items),
            "watchlist_count": len(watchlist),
            "nearest_saturation": nearest,
        },
        "forecasts": forecasts,
        "near_threshold_watchlist": watchlist,
        "methodology_note_zh": (
            f"基于各未饱和公开基准（<70%）的历史 SOTA 轨迹拟合带弱上限先验的四参数逻辑斯蒂（4PL）曲线，"
            f"并经 {BOOTSTRAP_RUNS} 次确定性残差自助法估计 95% 置信区间。"
            f"仅当有效观测点 ≥ {MIN_FIT_POINTS}、时间跨度 ≥ {MIN_SPAN_DAYS} 天、累计涨幅 ≥ {MIN_GAIN_PP:.0f}pp、"
            f"拟合优度 R² ≥ {MIN_R_SQUARED:.2f} 且自助法跨线比例达标时输出预计达 70% 时间；"
            "数据不足、走势平缓或拟合上限低于 70% 者均留空并明确标注原因，不作外推。"
        ),
        "methodology_note_en": (
            f"Fits a ceiling-regularized 4-parameter logistic (4PL) S-curve to each active unsaturated (<70%) "
            f"benchmark's dated SOTA frontier, with {BOOTSTRAP_RUNS}-replicate deterministic residual bootstrap 95% CIs. "
            f"Forecasts to the 70% threshold are emitted only when n ≥ {MIN_FIT_POINTS} dated points, span ≥ {MIN_SPAN_DAYS} days, "
            f"gain ≥ {MIN_GAIN_PP:.0f} pp, R² ≥ {MIN_R_SQUARED:.2f}, and bootstrap crossings are identifiable; "
            "sparse, flat, stale, or sub-70%-asymptote series return explicit null values and status reasons."
        ),
    }


def _index_active_benchmarks(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Collect active percentage benchmarks from ``saturation_quadrants`` keyed by canonical key."""
    quads = snapshot.get("saturation_quadrants")
    if not isinstance(quads, Mapping):
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    for band in ("low_saturation", "climbing", "warning", "near_saturated", "rolling_live"):
        for item in quads.get(band) or []:
            if not isinstance(item, Mapping):
                continue
            if str(item.get("source_id") or "") == "metr_time_horizons":
                continue
            if str(item.get("metric_unit") or "pct") != "pct":
                continue
            peak = item.get("peak_sota")
            if peak is None:
                continue
            item_id = str(item.get("id") or "").strip()
            name = str(item.get("name") or "").strip()
            canon = item_id or _norm_key(name)
            if not canon or canon in indexed:
                continue
            indexed[canon] = {
                "id": item_id or canon,
                "name": name,
                "norm_name": _norm_key(name),
                "source_id": str(item.get("source_id") or ""),
                "source_label": str(item.get("source_label") or ""),
                "track_zh": str(item.get("track_zh") or ""),
                "track_en": str(item.get("track_en") or ""),
                "peak_sota": round(float(peak), 1),
                "quadrant": band,
                "latest_date": str(item.get("latest_date") or ""),
                "is_rolling_live": band == "rolling_live" or item.get("benchmark_lifecycle") == "rolling_live",
            }
    return indexed


def build_recent_changes(
    *,
    saturation_quadrants: Mapping[str, Any],
    snapshot_date: str,
    latest_eval_date: str,
    previous_snapshot: Optional[Mapping[str, Any]] = None,
    epoch_data: Optional[Mapping[str, Any]] = None,
    swebench_data: Optional[Mapping[str, Any]] = None,
    eee_data: Optional[Mapping[str, Any]] = None,
    arc_prize_data: Optional[Mapping[str, Any]] = None,
    tau_bench_data: Optional[Mapping[str, Any]] = None,
    terminal_bench_data: Optional[Mapping[str, Any]] = None,
    kernelbench_data: Optional[Mapping[str, Any]] = None,
    cybergym_data: Optional[Mapping[str, Any]] = None,
    opencompass_vlm_data: Optional[Mapping[str, Any]] = None,
    medhelm_data: Optional[Mapping[str, Any]] = None,
    window_days: int = RECENT_WINDOW_DAYS,
) -> dict[str, Any]:
    """Detect recent SOTA jumps, newly saturated (>=70%) benchmarks, and newly added benchmarks."""
    curr_map = _index_active_benchmarks({"saturation_quadrants": saturation_quadrants})
    curr_by_norm = {v["norm_name"]: k for k, v in curr_map.items() if v["norm_name"]}

    as_of_d = _parse_iso_date(snapshot_date)
    latest_eval_d = _parse_iso_date(latest_eval_date) or as_of_d
    curve_cutoff_d = (latest_eval_d - timedelta(days=window_days)) if latest_eval_d else None

    sota_jumps_by_key: dict[str, dict[str, Any]] = {}
    newly_sat_by_key: dict[str, dict[str, Any]] = {}
    added_by_key: dict[str, dict[str, Any]] = {}

    baseline_date: Optional[str] = None
    has_prev = isinstance(previous_snapshot, Mapping) and isinstance(
        previous_snapshot.get("saturation_quadrants"), Mapping
    )

    if has_prev:
        assert previous_snapshot is not None
        baseline_date = str(previous_snapshot.get("snapshot_date") or "") or None
        prev_map = _index_active_benchmarks(previous_snapshot)
        prev_by_norm = {v["norm_name"]: v for v in prev_map.values() if v["norm_name"]}
        prev_stale_ids = {
            str(x.get("id") or "")
            for x in ((previous_snapshot.get("saturation_quadrants") or {}).get("stale_pending_retest") or [])
            if isinstance(x, Mapping) and x.get("id")
        }
        prev_stale_norms = {
            _norm_key(str(x.get("name") or ""))
            for x in ((previous_snapshot.get("saturation_quadrants") or {}).get("stale_pending_retest") or [])
            if isinstance(x, Mapping) and x.get("name")
        }

        for key, cur in curr_map.items():
            prev = prev_map.get(key) or prev_by_norm.get(cur["norm_name"])
            if prev is None:
                if key not in prev_stale_ids and cur["norm_name"] not in prev_stale_norms:
                    added_by_key[key] = {
                        "id": cur["id"],
                        "name": cur["name"],
                        "source_id": cur["source_id"],
                        "source_label": cur["source_label"],
                        "track_zh": cur["track_zh"],
                        "track_en": cur["track_en"],
                        "current_sota_pct": cur["peak_sota"],
                        "quadrant": cur["quadrant"],
                        "latest_eval_date": cur["latest_date"] or None,
                        "detected_date": snapshot_date,
                        "detection_source": "snapshot_diff",
                    }
                continue

            delta = round(cur["peak_sota"] - prev["peak_sota"], 1)
            crossed = (
                not cur["is_rolling_live"]
                and prev["peak_sota"] < SATURATION_THRESHOLD_PCT
                and cur["peak_sota"] >= SATURATION_THRESHOLD_PCT
            )
            if delta >= SNAPSHOT_JUMP_MIN_PP:
                sota_jumps_by_key[key] = {
                    "id": cur["id"],
                    "name": cur["name"],
                    "source_id": cur["source_id"],
                    "source_label": cur["source_label"],
                    "track_zh": cur["track_zh"],
                    "track_en": cur["track_en"],
                    "previous_sota_pct": prev["peak_sota"],
                    "current_sota_pct": cur["peak_sota"],
                    "delta_pp": delta,
                    "quadrant": cur["quadrant"],
                    "crossed_70": crossed,
                    "latest_eval_date": cur["latest_date"] or None,
                    "detected_date": snapshot_date,
                    "detection_source": "snapshot_diff",
                }
            if crossed:
                newly_sat_by_key[key] = {
                    "id": cur["id"],
                    "name": cur["name"],
                    "source_id": cur["source_id"],
                    "source_label": cur["source_label"],
                    "track_zh": cur["track_zh"],
                    "track_en": cur["track_en"],
                    "previous_sota_pct": prev["peak_sota"],
                    "current_sota_pct": cur["peak_sota"],
                    "delta_pp": delta,
                    "cross_70_date": cur["latest_date"] or snapshot_date,
                    "detected_date": snapshot_date,
                    "detection_source": "snapshot_diff",
                }

        # Carry forward still-fresh (<= window_days) snapshot-diff entries from previous_snapshot
        # so non-benchmark updates (e.g. ATS/marketplace) do not erase recent benchmark changes.
        prev_rc = previous_snapshot.get("recent_changes")
        if isinstance(prev_rc, Mapping) and as_of_d is not None:
            def _is_still_fresh(det_raw: Any) -> bool:
                dd = _parse_iso_date(det_raw)
                return dd is not None and 0 <= (as_of_d - dd).days <= window_days

            for old_item in prev_rc.get("added_benchmarks") or []:
                if not isinstance(old_item, Mapping):
                    continue
                if old_item.get("detection_source") != "snapshot_diff" or not _is_still_fresh(old_item.get("detected_date")):
                    continue
                ok_key = str(old_item.get("id") or "")
                if ok_key not in curr_map:
                    ok_key = curr_by_norm.get(_norm_key(str(old_item.get("name") or "")), "")
                if ok_key and ok_key not in added_by_key:
                    cur = curr_map[ok_key]
                    added_by_key[ok_key] = {
                        "id": cur["id"],
                        "name": cur["name"],
                        "source_id": cur["source_id"],
                        "source_label": cur["source_label"],
                        "track_zh": cur["track_zh"],
                        "track_en": cur["track_en"],
                        "current_sota_pct": cur["peak_sota"],
                        "quadrant": cur["quadrant"],
                        "latest_eval_date": cur["latest_date"] or None,
                        "detected_date": str(old_item.get("detected_date")),
                        "detection_source": "snapshot_diff",
                    }
            for old_item in prev_rc.get("newly_saturated") or []:
                if not isinstance(old_item, Mapping):
                    continue
                if old_item.get("detection_source") != "snapshot_diff" or not _is_still_fresh(old_item.get("detected_date")):
                    continue
                ok_key = str(old_item.get("id") or "")
                if ok_key not in curr_map:
                    ok_key = curr_by_norm.get(_norm_key(str(old_item.get("name") or "")), "")
                if ok_key and ok_key not in newly_sat_by_key and curr_map[ok_key]["peak_sota"] >= SATURATION_THRESHOLD_PCT:
                    cur = curr_map[ok_key]
                    newly_sat_by_key[ok_key] = {
                        "id": cur["id"],
                        "name": cur["name"],
                        "source_id": cur["source_id"],
                        "source_label": cur["source_label"],
                        "track_zh": cur["track_zh"],
                        "track_en": cur["track_en"],
                        "previous_sota_pct": old_item.get("previous_sota_pct"),
                        "current_sota_pct": cur["peak_sota"],
                        "delta_pp": old_item.get("delta_pp"),
                        "cross_70_date": old_item.get("cross_70_date"),
                        "detected_date": str(old_item.get("detected_date")),
                        "detection_source": "snapshot_diff",
                    }
            for old_item in prev_rc.get("sota_jumps") or []:
                if not isinstance(old_item, Mapping):
                    continue
                if old_item.get("detection_source") != "snapshot_diff" or not _is_still_fresh(old_item.get("detected_date")):
                    continue
                ok_key = str(old_item.get("id") or "")
                if ok_key not in curr_map:
                    ok_key = curr_by_norm.get(_norm_key(str(old_item.get("name") or "")), "")
                if ok_key and ok_key not in sota_jumps_by_key:
                    cur = curr_map[ok_key]
                    sota_jumps_by_key[ok_key] = {
                        "id": cur["id"],
                        "name": cur["name"],
                        "source_id": cur["source_id"],
                        "source_label": cur["source_label"],
                        "track_zh": cur["track_zh"],
                        "track_en": cur["track_en"],
                        "previous_sota_pct": old_item.get("previous_sota_pct"),
                        "current_sota_pct": cur["peak_sota"],
                        "delta_pp": old_item.get("delta_pp"),
                        "quadrant": cur["quadrant"],
                        "crossed_70": bool(old_item.get("crossed_70")),
                        "latest_eval_date": cur["latest_date"] or old_item.get("latest_eval_date"),
                        "detected_date": str(old_item.get("detected_date")),
                        "detection_source": "snapshot_diff",
                    }

    # Rolling 30-day frontier curve window anchored at latest_eval_date (deterministic across unchanged days)
    pts_by_id, pts_by_name = _collect_frontier_series_index(
        epoch_data=epoch_data,
        swebench_data=swebench_data,
        eee_data=eee_data,
        arc_prize_data=arc_prize_data,
        tau_bench_data=tau_bench_data,
        terminal_bench_data=terminal_bench_data,
        kernelbench_data=kernelbench_data,
        cybergym_data=cybergym_data,
        opencompass_vlm_data=opencompass_vlm_data,
        medhelm_data=medhelm_data,
    )

    if curve_cutoff_d is not None:
        for key, cur in curr_map.items():
            raw_pts = pts_by_id.get(key) or pts_by_name.get(cur["norm_name"]) or []
            cleaned = _clean_frontier_points(raw_pts)
            if len(cleaned) < 2:
                continue
            last_d, last_s = cleaned[-1]
            if last_d < curve_cutoff_d:
                continue

            before_cut = [p for p in cleaned if p[0] <= curve_cutoff_d]
            base_s = before_cut[-1][1] if before_cut else cleaned[0][1]
            delta = round(last_s - base_s, 1)

            first_ge70 = next((d for d, s in cleaned if s >= SATURATION_THRESHOLD_PCT), None)
            crossed_in_win = (
                not cur["is_rolling_live"]
                and base_s < SATURATION_THRESHOLD_PCT
                and last_s >= SATURATION_THRESHOLD_PCT
                and first_ge70 is not None
                and first_ge70 >= curve_cutoff_d
            )

            if delta >= CURVE_JUMP_MIN_PP and key not in sota_jumps_by_key:
                sota_jumps_by_key[key] = {
                    "id": cur["id"],
                    "name": cur["name"],
                    "source_id": cur["source_id"],
                    "source_label": cur["source_label"],
                    "track_zh": cur["track_zh"],
                    "track_en": cur["track_en"],
                    "previous_sota_pct": round(base_s, 1),
                    "current_sota_pct": round(last_s, 1),
                    "delta_pp": delta,
                    "quadrant": cur["quadrant"],
                    "crossed_70": crossed_in_win,
                    "latest_eval_date": last_d.isoformat(),
                    "detected_date": last_d.isoformat(),
                    "detection_source": "curve_30d",
                }
            if crossed_in_win and key not in newly_sat_by_key:
                newly_sat_by_key[key] = {
                    "id": cur["id"],
                    "name": cur["name"],
                    "source_id": cur["source_id"],
                    "source_label": cur["source_label"],
                    "track_zh": cur["track_zh"],
                    "track_en": cur["track_en"],
                    "previous_sota_pct": round(base_s, 1),
                    "current_sota_pct": round(last_s, 1),
                    "delta_pp": delta,
                    "cross_70_date": first_ge70.isoformat(),
                    "detected_date": first_ge70.isoformat(),
                    "detection_source": "curve_30d",
                }

        # Also check Epoch newly_saturated items crossing >= 70% within the rolling window
        for ep_ns in (epoch_data or {}).get("newly_saturated") or []:
            if not isinstance(ep_ns, Mapping):
                continue
            c70_d = _parse_iso_date(ep_ns.get("cross_70_date"))
            if c70_d is None or c70_d < curve_cutoff_d:
                continue
            nk = _norm_key(str(ep_ns.get("name") or ""))
            matched_key = curr_by_norm.get(nk)
            if not matched_key or matched_key in newly_sat_by_key:
                continue
            cur = curr_map[matched_key]
            if cur["is_rolling_live"] or cur["peak_sota"] < SATURATION_THRESHOLD_PCT:
                continue
            newly_sat_by_key[matched_key] = {
                "id": cur["id"],
                "name": cur["name"],
                "source_id": cur["source_id"],
                "source_label": cur["source_label"],
                "track_zh": cur["track_zh"],
                "track_en": cur["track_en"],
                "previous_sota_pct": None,
                "current_sota_pct": cur["peak_sota"],
                "delta_pp": None,
                "cross_70_date": c70_d.isoformat(),
                "detected_date": c70_d.isoformat(),
                "detection_source": "curve_30d",
            }

    sota_jumps = sorted(
        sota_jumps_by_key.values(),
        key=lambda x: (
            -(float(x["delta_pp"]) if x.get("delta_pp") is not None else 0.0),
            -float(x["current_sota_pct"]),
            x["name"],
        ),
    )[:10]

    newly_saturated = sorted(
        newly_sat_by_key.values(),
        key=lambda x: (
            str(x.get("cross_70_date") or x.get("detected_date") or ""),
            float(x["current_sota_pct"]),
        ),
        reverse=True,
    )[:10]

    added_benchmarks = sorted(
        added_by_key.values(),
        key=lambda x: (
            str(x.get("detected_date") or ""),
            -float(x["current_sota_pct"]),
            x["name"],
        ),
        reverse=True,
    )[:12]

    counts = {
        "sota_jumps": len(sota_jumps),
        "newly_saturated": len(newly_saturated),
        "added_benchmarks": len(added_benchmarks),
        "total": len(sota_jumps) + len(newly_saturated) + len(added_benchmarks),
    }
    return {
        "window_days": window_days,
        "as_of_date": snapshot_date,
        "latest_eval_date": latest_eval_date,
        "baseline_snapshot_date": baseline_date,
        "comparison_mode": "snapshot_diff_and_curve_window" if has_prev else "curve_window_only",
        "has_changes": counts["total"] > 0,
        "counts": counts,
        "sota_jumps": sota_jumps,
        "newly_saturated": newly_saturated,
        "added_benchmarks": added_benchmarks,
    }
