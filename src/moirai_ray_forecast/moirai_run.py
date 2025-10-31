from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np

try:
    from zoneinfo import ZoneInfo  # Python 3.9+
except Exception:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]


@dataclass(frozen=True)
class WeeklyAggregates:
    week_start_iso: str
    count: int
    avg_handle_minutes: float


def _parse_sf_datetime(value: str) -> Optional[datetime]:
    if not value or value.lower() == "null":
        return None
    v = value.strip()
    # Convert "+0000" → "+00:00" for fromisoformat compatibility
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
    # Normalize to Sunday 00:00:00 of the week in dt's timezone
    days_to_subtract = (dt.weekday() + 1) % 7
    start = (dt - timedelta(days=days_to_subtract)).replace(hour=0, minute=0, second=0, microsecond=0)
    return start


def _format_timestamp_with_millis(dt: datetime) -> str:
    # Format like: 2024-10-27T00:00:00.000 -0700
    s = dt.strftime("%Y-%m-%dT%H:%M:%S.%f %z")
    # Reduce micros to millis
    # example: 2024-10-27T00:00:00.000000 -0700 → 2024-10-27T00:00:00.000 -0700
    prefix, rest = s.split(".", 1)
    millis = rest[:3]
    tz = rest.split(" ")[1]
    return f"{prefix}.{millis} {tz}"


def _format_week_interval(start_dt: datetime) -> str:
    # Example: "Oct 27, 2024 - Nov 02, 2024"
    end_dt = start_dt + timedelta(days=6)
    return f"{start_dt.strftime('%b %d, %Y')} - {end_dt.strftime('%b %d, %Y')}"


def aggregate_weekly(
    rows: Iterable[Dict[str, str]],
    tz_name: str,
    time_field_priority: Tuple[str, ...] = ("RequestDateTime", "AcceptDateTime", "AssignedDateTime"),
) -> List[WeeklyAggregates]:
    tzinfo = ZoneInfo(tz_name) if ZoneInfo is not None else timezone.utc
    bucket_counts: Dict[datetime, int] = defaultdict(int)
    bucket_handle_sum_min: Dict[datetime, float] = defaultdict(float)

    for row in rows:
        raw_dt: Optional[datetime] = None
        for field in time_field_priority:
            raw_dt = _parse_sf_datetime(row.get(field, ""))
            if raw_dt is not None:
                break
        if raw_dt is None:
            continue
        dt_local = raw_dt.astimezone(tzinfo)
        week_start = _start_of_week_sunday(dt_local)

        # HandleTime assumed seconds → convert to minutes
        handle_seconds = row.get("HandleTime", "")
        try:
            handle_min = float(handle_seconds) / 60.0 if handle_seconds and handle_seconds.lower() != "null" else 0.0
        except Exception:
            handle_min = 0.0

        bucket_counts[week_start] += 1
        bucket_handle_sum_min[week_start] += handle_min

    results: List[WeeklyAggregates] = []
    for week_start in sorted(bucket_counts.keys()):
        count = bucket_counts[week_start]
        avg = (bucket_handle_sum_min[week_start] / count) if count > 0 else 0.0
        results.append(
            WeeklyAggregates(
                week_start_iso=_format_timestamp_with_millis(week_start),
                count=count,
                avg_handle_minutes=avg,
            )
        )
    return results


def _forecast_with_moirai(
    history: List[float],
    prediction_length: int,
    model_dir: str,
    quantiles: List[float],
) -> Dict[float, List[float]]:
    # Use Uni2TS Moirai 2.0 native API
    try:
        from uni2ts.model.moirai2 import Moirai2Module, Moirai2Forecast  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Uni2TS (moirai2) not found. Install prerequisites and try again:\n"
            "  python -m pip install --upgrade pip\n"
            "  python -m pip install 'torch>=2.2' 'transformers>=4.40' 'huggingface_hub>=0.24'\n"
            "  python -m pip install -e 'vendor_uni2ts[notebook]'\n"
            "Or clone Uni2TS and install: git clone https://github.com/SalesforceAIResearch/uni2ts.git && pip install -e 'uni2ts[notebook]'"
        ) from exc

    # Load module from local snapshot dir; if that fails, try repo id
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

    # Prepare batch=1, past_time x 1
    arr = np.asarray(history, dtype=float).reshape(-1, 1)
    preds = forecaster.predict(past_target=[arr])  # shape: (1, num_quantiles, future)
    preds = preds[0]  # (num_quantiles, future)

    # Map requested quantiles to nearest available in the model
    model_qs = list(module.quantile_levels)
    q_to_series: Dict[float, List[float]] = {}
    for q in quantiles:
        # Find nearest quantile in model_qs
        idx = int(np.argmin([abs(q - mq) for mq in model_qs]))
        q_to_series[q] = preds[idx].astype(float).tolist()
    return q_to_series


def write_output_csv(
    path: str,
    timestamps: List[str],
    vol_forecasts: Dict[float, List[float]],
    aht_forecasts: Dict[float, List[float]],
    channel: str,
    region: str,
    skill: str,
    custom: str,
    workload_type: str,
    time_zone_label: str,
    service_territory: str,
) -> None:
    header = [
        "Timestamp",
        "Channel",
        "Region",
        "Skill",
        "Custom",
        "Current Forecasted Volume",
        "Original Forecasted Volume",
        "Volume Adjustment Reason",
        "Forecasted Volume Upper Bound",
        "Forecasted Volume Lower Bound",
        "Current Forecasted Average Handle Time (Minutes)",
        "Original Forecasted Average Handle Time (Minutes)",
        "Average Handle Time Adjustment Reason",
        "Forecasted Average Handle Time Upper Bound",
        "Forecasted Average Handle Time Lower Bound",
        "Workload Type",
        "Time Zone",
        "Service Territory",
    ]

    qmed = 0.5
    qlo = 0.1
    qhi = 0.9

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, ts in enumerate(timestamps):
            vol_mid = vol_forecasts.get(qmed, [None] * len(timestamps))[i]
            vol_up = vol_forecasts.get(qhi, [None] * len(timestamps))[i]
            vol_lo = vol_forecasts.get(qlo, [None] * len(timestamps))[i]
            aht_mid = aht_forecasts.get(qmed, [None] * len(timestamps))[i]
            aht_up = aht_forecasts.get(qhi, [None] * len(timestamps))[i]
            aht_lo = aht_forecasts.get(qlo, [None] * len(timestamps))[i]

            w.writerow([
                ts,
                channel,
                region,
                skill,
                custom,
                f"{round(vol_mid) if vol_mid is not None else ''}",
                f"{round(vol_mid) if vol_mid is not None else ''}",
                "",
                f"{round(vol_up) if vol_up is not None else ''}",
                f"{round(vol_lo) if vol_lo is not None else ''}",
                f"{aht_mid:.1f}" if isinstance(aht_mid, (float, int)) else "",
                f"{aht_mid:.1f}" if isinstance(aht_mid, (float, int)) else "",
                "",
                f"{aht_up:.1f}" if isinstance(aht_up, (float, int)) else "",
                f"{aht_lo:.1f}" if isinstance(aht_lo, (float, int)) else "",
                workload_type,
                time_zone_label,
                service_territory,
            ])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="moirai-run",
        description=(
            "Aggregate weekly volume and AHT from CSV, forecast with Salesforce Moirai (Uni2TS), and emit formatted CSV."
        ),
    )
    p.add_argument("--input", required=True, help="Path to input CSV with Salesforce fields")
    p.add_argument("--output", required=True, help="Path to output CSV")
    p.add_argument(
        "--model-dir",
        default="./models",
        help="Directory containing the downloaded 'Salesforce/moirai-2.0-R-small' snapshot",
    )
    p.add_argument(
        "--repo-id",
        default="Salesforce/moirai-2.0-R-small",
        help="HF repo id used to auto-download if model-dir is empty",
    )
    p.add_argument("--horizon", type=int, default=3, help="Number of future weeks to forecast (default: 3)")
    p.add_argument("--timezone", default="America/Los_Angeles", help="IANA timezone, e.g., America/Los_Angeles")
    p.add_argument(
        "--time-zone-label",
        default="(GMT-07:00) Pacific Daylight Time (America/Los_Angeles)",
        help="Display label for Time Zone column",
    )
    p.add_argument("--channel", default="Case")
    p.add_argument("--region", default="")
    p.add_argument("--skill", default="")
    p.add_argument("--custom", default="")
    p.add_argument("--service-territory", default="SF")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Support stdin with --input - and validate path when a filename is provided
    if args.input == "-":
        reader = csv.DictReader(sys.stdin)
        weekly = aggregate_weekly(reader, tz_name=args.timezone)
    else:
        if not os.path.exists(args.input):
            parser.error(f"Input file not found: {args.input}")
            return 2
        with open(args.input, "r", newline="") as f:
            reader = csv.DictReader(f)
            weekly = aggregate_weekly(reader, tz_name=args.timezone)

    if not weekly:
        # Create an empty output with header only
        write_output_csv(
            path=args.output,
            timestamps=[],
            vol_forecasts={0.1: [], 0.5: [], 0.9: []},
            aht_forecasts={0.1: [], 0.5: [], 0.9: []},
            channel=args.channel,
            region=args.region,
            skill=args.skill,
            custom=args.custom,
            workload_type="H",
            time_zone_label=args.time_zone_label,
            service_territory=args.service_territory,
        )
        return 0

    # Build training histories
    hist_vol: List[float] = [w.count for w in weekly]
    hist_aht: List[float] = [w.avg_handle_minutes for w in weekly]

    # Build future weekly timestamps
    tzinfo = ZoneInfo(args.timezone) if ZoneInfo is not None else timezone.utc
    last_week_start = _parse_sf_datetime(weekly[-1].week_start_iso.replace(" ", ""))  # strip space before %z
    if last_week_start is None:
        last_week_start = datetime.now(tzinfo).replace(hour=0, minute=0, second=0, microsecond=0)
        last_week_start = _start_of_week_sunday(last_week_start)
    future_ts: List[str] = []
    base = last_week_start.astimezone(tzinfo)
    for i in range(args.horizon):
        ts = base + timedelta(weeks=i + 1)
        ts = ts.replace(hour=0, minute=0, second=0, microsecond=0)
        future_ts.append(_format_week_interval(ts))

    # Ensure model directory is present; if empty, try auto-download
    model_dir = args.model_dir
    try:
        needs_download = (not os.path.exists(model_dir)) or (os.path.isdir(model_dir) and not os.listdir(model_dir))
        if needs_download:
            from huggingface_hub import snapshot_download  # type: ignore
            os.makedirs(model_dir, exist_ok=True)
            model_dir = snapshot_download(
                repo_id=args.repo_id,
                local_dir=model_dir,
                local_dir_use_symlinks=False,
            )
    except Exception:
        # If we can't download (no net or no hub), we'll rely on fallback in _forecast_with_moirai
        pass

    quantiles = [0.1, 0.5, 0.9]
    try:
        vol_fc = _forecast_with_moirai(hist_vol, args.horizon, model_dir, quantiles)
        aht_fc = _forecast_with_moirai(hist_aht, args.horizon, model_dir, quantiles)
    except RuntimeError as exc:
        parser.error(str(exc))
        return 2

    write_output_csv(
        path=args.output,
        timestamps=future_ts,
        vol_forecasts=vol_fc,
        aht_forecasts=aht_fc,
        channel=args.channel,
        region=args.region,
        skill=args.skill,
        custom=args.custom,
        workload_type="H",
        time_zone_label=args.time_zone_label,
        service_territory=args.service_territory,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

