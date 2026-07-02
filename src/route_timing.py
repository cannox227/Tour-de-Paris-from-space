from __future__ import annotations

from datetime import datetime, timedelta
import json
import math
from pathlib import Path

import gpxpy.geo
import pandas as pd


def cumulative_distance_km(points: pd.DataFrame) -> pd.Series:
    if points.empty:
        return pd.Series(dtype="float64", index=points.index, name="distance_km")

    distances = [0.0]
    for i in range(1, len(points)):
        prev = points.iloc[i - 1]
        curr = points.iloc[i]
        step_m = gpxpy.geo.distance(
            prev["lat"],
            prev["lon"],
            prev.get("elevation_m"),
            curr["lat"],
            curr["lon"],
            curr.get("elevation_m"),
        ) or 0.0
        distances.append(distances[-1] + step_m / 1000)
    return pd.Series(distances, index=points.index, name="distance_km")


def moving_time_hours(distance_km: pd.Series, speed_kmh: float) -> pd.Series:
    return distance_km / speed_kmh


def break_count(distance_km: pd.Series, break_every_km: float) -> pd.Series:
    if break_every_km <= 0:
        return pd.Series(0, index=distance_km.index, dtype="int64")
    if distance_km.empty:
        return pd.Series(dtype="int64", index=distance_km.index)

    total_distance = float(distance_km.max())
    max_breaks = max(int(math.floor((total_distance - break_every_km) / break_every_km)), 0)
    raw_breaks = distance_km.apply(lambda d: int(math.floor(d / break_every_km))).astype("int64")
    return raw_breaks.clip(upper=max_breaks)


def elapsed_time_hours(
    distance_km: pd.Series,
    speed_kmh: float,
    break_every_km: float = 25.0,
    break_minutes: float = 15.0,
) -> pd.Series:
    moving = moving_time_hours(distance_km, speed_kmh)
    breaks = break_count(distance_km, break_every_km) * (break_minutes / 60.0)
    return moving + breaks


def assign_timestamps(
    points: pd.DataFrame,
    stage_start: datetime,
    speed_kmh: float,
    break_every_km: float = 25.0,
    break_minutes: float = 15.0,
) -> pd.DataFrame:
    out = points.copy()
    out["distance_km"] = cumulative_distance_km(out)
    out["elapsed_hours"] = elapsed_time_hours(
        out["distance_km"],
        speed_kmh=speed_kmh,
        break_every_km=break_every_km,
        break_minutes=break_minutes,
    )
    out["break_count"] = break_count(out["distance_km"], break_every_km)
    out["synthetic_time"] = out["elapsed_hours"].apply(
        lambda h: stage_start + timedelta(hours=float(h))
    )
    return out


def save_timed_points(
    points: pd.DataFrame,
    output_path: str | Path,
    metadata: dict | None = None,
) -> tuple[Path, Path]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    export = points.copy()
    if "synthetic_time" in export.columns:
        export["synthetic_time"] = pd.to_datetime(export["synthetic_time"]).astype("string")
    export.to_csv(output_path, index=False)

    meta_path = output_path.with_suffix(output_path.suffix + ".meta.json")
    meta_path.write_text(json.dumps(metadata or {}, indent=2, default=str))
    return output_path, meta_path


def _demo() -> None:
    points = pd.DataFrame(
        {
            "lat": [0.0, 0.0, 0.0],
            "lon": [0.0, 0.225, 0.45],
            "elevation_m": [0.0, 0.0, 0.0],
        }
    )
    timed = assign_timestamps(
        points,
        datetime(2026, 7, 5, 8, 0),
        speed_kmh=25.0,
        break_every_km=25.0,
        break_minutes=15.0,
    )
    assert round(float(timed["distance_km"].iloc[-1])) == 50
    assert int(timed["break_count"].iloc[-1]) == 1
    assert timed["synthetic_time"].iloc[0] == datetime(2026, 7, 5, 8, 0)
    out_path, meta_path = save_timed_points(timed, Path("/tmp/route_timing_demo.csv"), {"speed_kmh": 25.0})
    assert out_path.exists()
    assert meta_path.exists()


if __name__ == "__main__":
    _demo()
    print("ok")
