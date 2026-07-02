from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr


def open_era5_dataset(path: str | Path) -> xr.Dataset:
    return xr.open_dataset(path)


def time_coord_name(ds: xr.Dataset) -> str:
    for name in ("valid_time", "time"):
        if name in ds.coords:
            return name
    raise KeyError("No time coordinate found; expected 'valid_time' or 'time'.")


def temperature_celsius(ds: xr.Dataset, var_name: str = "t2m") -> xr.DataArray:
    return ds[var_name] - 273.15


def dataset_bounds(ds: xr.Dataset) -> dict[str, float]:
    return {
        "west": float(ds.longitude.min()),
        "east": float(ds.longitude.max()),
        "south": float(ds.latitude.min()),
        "north": float(ds.latitude.max()),
    }


def clip_route_to_dataset_bounds(route_points: pd.DataFrame, ds: xr.Dataset) -> pd.DataFrame:
    bounds = dataset_bounds(ds)
    mask = (
        route_points["lon"].between(bounds["west"], bounds["east"])
        & route_points["lat"].between(bounds["south"], bounds["north"])
    )
    return route_points.loc[mask].copy()


def plot_temperature_map(
    ds: xr.Dataset,
    var_name: str = "t2m",
    time_index: int = 0,
    ax=None,
    cmap: str = "coolwarm",
):
    ax = ax or plt.gca()
    time_name = time_coord_name(ds)
    temp_c = temperature_celsius(ds, var_name=var_name).isel({time_name: time_index})
    timestamp = pd.Timestamp(temp_c[time_name].item())

    mesh = ax.pcolormesh(
        temp_c.longitude,
        temp_c.latitude,
        temp_c,
        shading="auto",
        cmap=cmap,
    )
    ax.set_title(f"{var_name} at {timestamp}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    return mesh


def plot_temperature_with_route(
    ds: xr.Dataset,
    route_points: pd.DataFrame,
    var_name: str = "t2m",
    time_index: int = 0,
    ax=None,
    cmap: str = "coolwarm",
):
    ax = ax or plt.gca()
    mesh = plot_temperature_map(ds, var_name=var_name, time_index=time_index, ax=ax, cmap=cmap)
    clipped = clip_route_to_dataset_bounds(route_points, ds)
    if not clipped.empty:
        ax.plot(clipped["lon"], clipped["lat"], color="black", linewidth=1.5, label="Route in extent")
        ax.legend()
    return mesh


def plot_route_colored_by_temperature(sampled_points: pd.DataFrame, ax=None, cmap: str = "plasma"):
    ax = ax or plt.gca()
    scatter = ax.scatter(
        sampled_points["lon"],
        sampled_points["lat"],
        c=sampled_points["temperature_c"],
        s=8,
        cmap=cmap,
    )
    ax.set_title("Route colored by sampled temperature")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal")
    return scatter


def plot_temperature_profile(sampled_points: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    ax.plot(sampled_points["distance_km"], sampled_points["temperature_c"], color="tab:red")
    ax.set_title("Temperature along route")
    ax.set_xlabel("Distance from start (km)")
    ax.set_ylabel("Temperature (°C)")
    return ax


def plot_daily_temperature_panels(sampled_points: pd.DataFrame):
    files = sorted(sampled_points["file"].unique())
    fig, axes = plt.subplots(len(files), 1, figsize=(10, 3 * len(files)), sharex=False)
    if len(files) == 1:
        axes = [axes]

    for ax, file in zip(axes, files):
        day_points = sampled_points.loc[sampled_points["file"] == file]
        ax.plot(day_points["distance_km"], day_points["temperature_c"], color="tab:red")
        ax.set_title(file.replace(".gpx", ""))
        ax.set_ylabel("°C")

    axes[-1].set_xlabel("Distance from start (km)")
    plt.tight_layout()
    return fig, axes


def plot_daily_temperature_figures(sampled_points: pd.DataFrame):
    figures = []
    for file in sorted(sampled_points["file"].unique()):
        day_points = sampled_points.loc[sampled_points["file"] == file]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(day_points["distance_km"], day_points["temperature_c"], color="tab:red")
        ax.set_title(file.replace(".gpx", ""))
        ax.set_xlabel("Distance from start (km)")
        ax.set_ylabel("Temperature (°C)")
        plt.tight_layout()
        figures.append((file, fig, ax))
    return figures


def _demo() -> None:
    ds = xr.Dataset(
        {
            "t2m": (("valid_time", "latitude", "longitude"), [[[273.15, 274.15], [275.15, 276.15]]])
        },
        coords={
            "valid_time": pd.to_datetime(["2026-07-05 06:00"]),
            "latitude": [49.0, 48.5],
            "longitude": [2.0, 2.5],
        },
    )
    clipped = clip_route_to_dataset_bounds(
        pd.DataFrame({"lat": [48.75, 50.0], "lon": [2.25, 10.0]}),
        ds,
    )
    sampled_points = pd.DataFrame(
        {
            "file": ["day-1.gpx", "day-1.gpx"],
            "lon": [2.0, 2.5],
            "lat": [49.0, 48.5],
            "distance_km": [0.0, 25.0],
            "temperature_c": [0.0, 3.0],
        }
    )
    assert time_coord_name(ds) == "valid_time"
    assert round(float(temperature_celsius(ds).max())) == 3
    assert len(clipped) == 1
    assert len(plot_daily_temperature_panels(sampled_points)[1]) == 1
    assert len(plot_daily_temperature_figures(sampled_points)) == 1


if __name__ == "__main__":
    _demo()
    print("ok")
