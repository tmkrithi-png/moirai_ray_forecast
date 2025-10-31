from __future__ import annotations

import argparse
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _parse_sf_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value or str(value).lower() == "null":
        return None
    v = str(value).strip()
    if len(v) >= 5 and (v[-5] in {"+", "-"}) and v[-3] != ":":
        v = f"{v[:-2]}:{v[-2:]}"
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _start_of_week_sunday(dt: datetime) -> datetime:
    days_to_subtract = (dt.weekday() + 1) % 7
    start = (dt - timedelta(days=days_to_subtract)).replace(hour=0, minute=0, second=0, microsecond=0)
    return start


def _format_week_interval(start_dt: datetime) -> str:
    end_dt = start_dt + timedelta(days=6)
    return f"{start_dt.strftime('%b %d, %Y')} - {end_dt.strftime('%b %d, %Y')}"


def _forecast_with_moirai_numpy(history: List[float], prediction_length: int, model_dir: str, quantiles: List[float]) -> Dict[float, List[float]]:
    from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast  # type: ignore

    try:
        module = Moirai2Module.from_pretrained(model_dir)
    except Exception:
        module = Moirai2Module.from_pretrained("Salesforce/moirai-2.0-R-small")

    context_length = min(len(history), getattr(module, "max_seq_len", len(history)))
    if context_length <= 0:
        raise RuntimeError("History is empty; cannot forecast.")

    forecaster = Moirai2Forecast(
        prediction_length=prediction_length,
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
        context_length=context_length,
        module=module,
    )

    arr = np.asarray(history, dtype=float).reshape(-1, 1)
    preds = forecaster.predict(past_target=[arr])[0]

    model_qs = list(module.quantile_levels)
    q_to_series: Dict[float, List[float]] = {}
    for q in quantiles:
        idx = int(np.argmin([abs(q - mq) for mq in model_qs]))
        q_to_series[q] = preds[idx].astype(float).tolist()
    return q_to_series


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="moirai-ray",
        description="Use Ray Data to read/clean/aggregate CSV, forecast with Moirai, then write outputs.",
    )
    p.add_argument("--input", required=True, help="Input CSV path")
    p.add_argument("--output", required=True, help="Output CSV file path (single file)")
    p.add_argument("--model-dir", default="./models", help="Directory with downloaded Moirai snapshot")
    p.add_argument("--repo-id", default="Salesforce/moirai-2.0-R-small", help="Repo id for auto-download if needed")
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--timezone", default="America/Los_Angeles")
    p.add_argument("--time-zone-label", default="(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)")
    p.add_argument("--channel", default="Case")
    p.add_argument("--region", default="")
    p.add_argument("--skill", default="")
    p.add_argument("--custom", default="")
    p.add_argument("--service-territory", default="SF")
    p.add_argument("--address", default=None, help="Ray cluster address (e.g., 'auto' or 'ray://...'). If omitted, tries auto then local.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        import ray
        import ray.data as rd
    except Exception as exc:  # noqa: BLE001
        parser.error(
            "Ray Data is required. Install with: python -m pip install 'ray[data]'\n"
            f"Details: {exc}"
        )
        return 2

    # Ensure model is present; auto-download if empty
    needs_download = (not os.path.exists(args.model_dir)) or (os.path.isdir(args.model_dir) and not os.listdir(args.model_dir))
    if needs_download:
        try:
            from huggingface_hub import snapshot_download  # type: ignore
            os.makedirs(args.model_dir, exist_ok=True)
            snapshot_download(repo_id=args.repo_id, local_dir=args.model_dir, local_dir_use_symlinks=False)
        except Exception as exc:  # noqa: BLE001
            parser.error(f"Failed to download model snapshot: {exc}")
            return 2

    # Connect to Ray cluster if provided/available; otherwise start local Ray
    try:
        if args.address:
            ray.init(address=args.address, ignore_reinit_error=True)
        else:
            # Prefer auto-discovery (Ray Job / running cluster), then fallback to local
            try:
                ray.init(address="auto", ignore_reinit_error=True)
            except Exception:
                ray.init(ignore_reinit_error=True, include_dashboard=False)
    except Exception as exc:  # noqa: BLE001
        parser.error(f"Failed to initialize Ray: {exc}")
        return 2

    ds = rd.read_csv(args.input)

    tz_name = args.timezone

    def clean_batch(pdf: pd.DataFrame) -> pd.DataFrame:
        from zoneinfo import ZoneInfo

        def pick_dt(row: pd.Series) -> Optional[datetime]:
            for col in ("RequestDateTime", "AcceptDateTime", "AssignedDateTime"):
                dt = _parse_sf_datetime(row.get(col))
                if dt is not None:
                    return dt
            return None

        pdf = pdf.copy()
        tzinfo = ZoneInfo(tz_name)
        dts: List[Optional[datetime]] = [pick_dt(row) for _, row in pdf.iterrows()]
        # localize and start-of-week
        week_starts: List[Optional[datetime]] = []
        for dt in dts:
            if dt is None:
                week_starts.append(None)
            else:
                local = dt.astimezone(tzinfo)
                week_starts.append(_start_of_week_sunday(local))
        pdf["week_start"] = week_starts

        # handle time minutes
        def to_minutes(x) -> float:
            try:
                if x is None or str(x).lower() == "null" or str(x).strip() == "":
                    return 0.0
                return float(x) / 60.0
            except Exception:
                return 0.0

        pdf["one"] = 1
        pdf["handle_minutes"] = pdf.get("HandleTime", 0).apply(to_minutes)
        pdf = pdf[pdf["week_start"].notna()]  # drop rows without time
        return pdf[["week_start", "one", "handle_minutes"]]

    ds = ds.map_batches(clean_batch, batch_format="pandas")
    from ray.data.aggregate import Sum, Mean  # type: ignore
    agg = (
        ds.groupby("week_start")
        .aggregate(
            Sum("one"),
            Mean("handle_minutes"),
        )
        .sort("week_start")
    )

    pdf_hist = agg.to_pandas()
    # Older Ray names aggregates like 'sum(one)' and 'mean(handle_minutes)'
    rename_map = {}
    if "sum(one)" in pdf_hist.columns:
        rename_map["sum(one)"] = "weekly_volume"
    if "mean(handle_minutes)" in pdf_hist.columns:
        rename_map["mean(handle_minutes)"] = "aht_minutes"
    if rename_map:
        pdf_hist = pdf_hist.rename(columns=rename_map)

    # Ensure week_start is timezone-aware in the requested timezone
    pdf_hist["week_start"] = pd.to_datetime(pdf_hist["week_start"], errors="coerce")
    from zoneinfo import ZoneInfo
    tzinfo = ZoneInfo(tz_name)
    try:
        if getattr(pdf_hist["week_start"].dt, "tz", None) is None:
            pdf_hist["week_start"] = pdf_hist["week_start"].dt.tz_localize(tzinfo)
        else:
            pdf_hist["week_start"] = pdf_hist["week_start"].dt.tz_convert(tzinfo)
    except Exception:
        # Fallback: localize naive timestamps
        pdf_hist["week_start"] = pdf_hist["week_start"].dt.tz_localize(tzinfo, nonexistent="shift_forward", ambiguous="NaT")

    hist_vol = pdf_hist["weekly_volume"].astype(float).tolist()
    hist_aht = pdf_hist["aht_minutes"].astype(float).tolist()

    # Build future weekly intervals
    if pdf_hist.empty:
        out = pd.DataFrame(columns=[
            "Timestamp","Channel","Region","Skill","Custom","Current Forecasted Volume","Original Forecasted Volume","Volume Adjustment Reason","Forecasted Volume Upper Bound","Forecasted Volume Lower Bound","Current Forecasted Average Handle Time (Minutes)","Original Forecasted Average Handle Time (Minutes)","Average Handle Time Adjustment Reason","Forecasted Average Handle Time Upper Bound","Forecasted Average Handle Time Lower Bound","Workload Type","Time Zone","Service Territory",
        ])
        out.to_csv(args.output, index=False)
        return 0

    last_week_start = pdf_hist["week_start"].iloc[-1]
    # pandas.Timestamp handling for tz-awareness
    try:
        if getattr(last_week_start, "tz", None) is None:
            base_ts = last_week_start.tz_localize(tzinfo)
        else:
            base_ts = last_week_start.tz_convert(tzinfo)
        base = base_ts.to_pydatetime().replace(hour=0, minute=0, second=0, microsecond=0)
    except Exception:
        # Fallback for plain datetime
        base = (last_week_start.replace(tzinfo=tzinfo) if getattr(last_week_start, "tzinfo", None) is None else last_week_start).replace(hour=0, minute=0, second=0, microsecond=0)
    future_intervals: List[str] = []
    for i in range(args.horizon):
        start = base + timedelta(weeks=i + 1)
        future_intervals.append(_format_week_interval(start))

    # Forecast both series independently (median + bounds)
    quantiles = [0.1, 0.5, 0.9]
    vol_fc = _forecast_with_moirai_numpy(hist_vol, args.horizon, args.model_dir, quantiles)
    aht_fc = _forecast_with_moirai_numpy(hist_aht, args.horizon, args.model_dir, quantiles)

    def round_or_empty(x):
        return "" if x is None else str(int(round(float(x))))

    def fmt_float1(x):
        return "" if x is None else f"{float(x):.1f}"

    out_pdf = pd.DataFrame({
        "Timestamp": future_intervals,
        "Channel": args.channel,
        "Region": args.region,
        "Skill": args.skill,
        "Custom": args.custom,
        "Current Forecasted Volume": [round_or_empty(v) for v in vol_fc[0.5]],
        "Original Forecasted Volume": [round_or_empty(v) for v in vol_fc[0.5]],
        "Volume Adjustment Reason": [""] * args.horizon,
        "Forecasted Volume Upper Bound": [round_or_empty(v) for v in vol_fc[0.9]],
        "Forecasted Volume Lower Bound": [round_or_empty(v) for v in vol_fc[0.1]],
        "Current Forecasted Average Handle Time (Minutes)": [fmt_float1(v) for v in aht_fc[0.5]],
        "Original Forecasted Average Handle Time (Minutes)": [fmt_float1(v) for v in aht_fc[0.5]],
        "Average Handle Time Adjustment Reason": [""] * args.horizon,
        "Forecasted Average Handle Time Upper Bound": [fmt_float1(v) for v in aht_fc[0.9]],
        "Forecasted Average Handle Time Lower Bound": [fmt_float1(v) for v in aht_fc[0.1]],
        "Workload Type": ["H"] * args.horizon,
        "Time Zone": [args.time_zone_label] * args.horizon,
        "Service Territory": [args.service_territory] * args.horizon,
    })

    # Bring back to Ray for further processing if desired
    ds_out = rd.from_pandas(out_pdf)
    # Write single CSV for compatibility
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_pdf.to_csv(args.output, index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

