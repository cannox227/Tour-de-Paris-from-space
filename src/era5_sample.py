from __future__ import annotations

import pandas as pd
import xarray as xr

from era5_visualization import time_coord_name


def sample_temperature_to_points(
    ds: xr.Dataset,
    points_df: pd.DataFrame,
    var_name: str = "t2m",
    time_col: str = "synthetic_time",
) -> pd.DataFrame:
    out = points_df.copy()
    out[time_col] = pd.to_datetime(out[time_col])

    time_name = time_coord_name(ds)
    sampled = ds[var_name].interp(
        longitude=xr.DataArray(out["lon"].to_numpy(), dims="points"),
        latitude=xr.DataArray(out["lat"].to_numpy(), dims="points"),
        **{time_name: xr.DataArray(out[time_col].to_numpy(), dims="points")},
    )

    out["temperature_c"] = sampled.to_numpy() - 273.15
    return out


def stage_temperature_summary(sampled_points: pd.DataFrame) -> pd.DataFrame:
    summary = (
        sampled_points.groupby("file", as_index=False)
        .agg(
            temp_min_c=("temperature_c", "min"),
            temp_mean_c=("temperature_c", "mean"),
            temp_max_c=("temperature_c", "max"),
            start_time=("synthetic_time", "min"),
            finish_time=("synthetic_time", "max"),
            distance_km=("distance_km", "max"),
        )
    )
    summary["day"] = summary["file"].str.replace(".gpx", "", regex=False)
    return summary


def hottest_point(sampled_points: pd.DataFrame) -> pd.Series:
    idx = sampled_points["temperature_c"].idxmax()
    return sampled_points.loc[idx]


def _demo() -> None:
    ds = xr.Dataset(
        {
            "t2m": (("valid_time", "latitude", "longitude"), [[[273.15, 274.15], [275.15, 276.15]]])
        },
        coords={
            "valid_time": pd.to_datetime(["2025-07-05 06:45"]),
            "latitude": [49.0, 48.75],
            "longitude": [2.25, 2.5],
        },
    )
    points = pd.DataFrame(
        {
            "file": ["day-1.gpx", "day-1.gpx"],
            "lat": [49.0, 48.75],
            "lon": [2.25, 2.5],
            "distance_km": [0.0, 25.0],
            "synthetic_time": pd.to_datetime(["2025-07-05 06:45", "2025-07-05 06:45"]),
        }
    )
    sampled = sample_temperature_to_points(ds, points)
    summary = stage_temperature_summary(sampled)
    assert round(float(sampled["temperature_c"].iloc[0]), 1) == 0.0
    assert round(float(sampled["temperature_c"].iloc[1]), 1) == 3.0
    assert len(summary) == 1
    assert hottest_point(sampled)["distance_km"] == 25.0


if __name__ == "__main__":
    _demo()
    print("ok")
