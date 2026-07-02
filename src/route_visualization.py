from __future__ import annotations

import math

import contextily as cx
import geopandas as gpd
from matplotlib import cm, colors
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import LineString


def routes_gdf_from_points(points_df: pd.DataFrame) -> gpd.GeoDataFrame:
    rows = []
    for file, group in points_df.groupby("file", sort=True):
        coords = list(group[["lon", "lat"]].itertuples(index=False, name=None))
        if len(coords) < 2:
            continue
        rows.append({"file": file, "geometry": LineString(coords)})
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def plot_route_on_basemap(route_gdf: gpd.GeoDataFrame, ax=None, linewidth: float = 3):
    ax = ax or plt.gca()
    gdf_3857 = route_gdf.to_crs(epsg=3857)
    gdf_3857.plot(ax=ax, linewidth=linewidth, color="red")
    cx.add_basemap(ax, source=cx.providers.CartoDB.Positron)
    ax.set_axis_off()
    return ax


def plot_daily_routes_on_basemap(route_gdf: gpd.GeoDataFrame, linewidth: float = 3):
    files = sorted(route_gdf["file"].unique())
    n = len(files)
    ncols = 2
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5 * nrows))
    axes = [axes] if n == 1 else axes.ravel()

    for ax, file in zip(axes, files):
        day_gdf = route_gdf.loc[route_gdf["file"] == file]
        plot_route_on_basemap(day_gdf, ax=ax, linewidth=linewidth)
        ax.set_title(file.replace(".gpx", ""))

    for ax in axes[len(files):]:
        ax.remove()

    plt.tight_layout()
    return fig, axes


def _colored_segments_gdf(points_df: pd.DataFrame) -> gpd.GeoDataFrame:
    rows = []
    for file, group in points_df.groupby("file", sort=True):
        sort_col = "synthetic_time" if "synthetic_time" in group.columns else None
        if sort_col:
            group = group.sort_values(sort_col).reset_index(drop=True)
        else:
            group = group.reset_index(drop=True)
        for i in range(len(group) - 1):
            a = group.iloc[i]
            b = group.iloc[i + 1]
            rows.append(
                {
                    "file": file,
                    "temperature_c": float((a["temperature_c"] + b["temperature_c"]) / 2),
                    "geometry": LineString([(a["lon"], a["lat"]), (b["lon"], b["lat"])]),
                }
            )
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


def plot_temperature_route_on_basemap(
    sampled_points: pd.DataFrame,
    ax=None,
    linewidth: float = 3,
    cmap: str = "plasma",
):
    ax = ax or plt.gca()
    seg_gdf = _colored_segments_gdf(sampled_points).to_crs(epsg=3857)
    temp_min = float(sampled_points["temperature_c"].min())
    temp_max = float(sampled_points["temperature_c"].max())

    seg_gdf.plot(
        ax=ax,
        column="temperature_c",
        cmap=cmap,
        linewidth=linewidth,
        vmin=temp_min,
        vmax=temp_max,
        legend=False,
    )
    cx.add_basemap(ax, source=cx.providers.CartoDB.Positron)
    ax.set_axis_off()

    norm = colors.Normalize(vmin=temp_min, vmax=temp_max)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    return ax, sm


def plot_daily_temperature_routes_on_basemap(
    sampled_points: pd.DataFrame,
    linewidth: float = 3,
    cmap: str = "plasma",
):
    files = sorted(sampled_points["file"].unique())
    n = len(files)
    ncols = 2
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 5 * nrows))
    axes = [axes] if n == 1 else axes.ravel()

    temp_min = float(sampled_points["temperature_c"].min())
    temp_max = float(sampled_points["temperature_c"].max())

    for ax, file in zip(axes, files):
        day_points = sampled_points.loc[sampled_points["file"] == file].copy()
        seg_gdf = _colored_segments_gdf(day_points).to_crs(epsg=3857)
        seg_gdf.plot(
            ax=ax,
            column="temperature_c",
            cmap=cmap,
            linewidth=linewidth,
            vmin=temp_min,
            vmax=temp_max,
            legend=False,
        )
        cx.add_basemap(ax, source=cx.providers.CartoDB.Positron)
        ax.set_title(file.replace(".gpx", ""))
        ax.set_axis_off()

    for ax in axes[len(files):]:
        ax.remove()

    norm = colors.Normalize(vmin=temp_min, vmax=temp_max)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])

    fig.colorbar(sm, ax=axes[:len(files)], label="Temperature (°C)", shrink=0.7)
    plt.tight_layout()
    return fig, axes, sm


def plot_daily_temperature_route_figures_on_basemap(
    sampled_points: pd.DataFrame,
    linewidth: float = 3,
    cmap: str = "plasma",
):
    figures = []
    temp_min = float(sampled_points["temperature_c"].min())
    temp_max = float(sampled_points["temperature_c"].max())

    for file in sorted(sampled_points["file"].unique()):
        day_points = sampled_points.loc[sampled_points["file"] == file].copy()
        seg_gdf = _colored_segments_gdf(day_points).to_crs(epsg=3857)

        fig, ax = plt.subplots(figsize=(8, 10))
        seg_gdf.plot(
            ax=ax,
            column="temperature_c",
            cmap=cmap,
            linewidth=linewidth,
            vmin=temp_min,
            vmax=temp_max,
            legend=False,
        )
        cx.add_basemap(ax, source=cx.providers.CartoDB.Positron)
        ax.set_title(file.replace(".gpx", ""))
        ax.set_axis_off()

        norm = colors.Normalize(vmin=temp_min, vmax=temp_max)
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Temperature (°C)")

        plt.tight_layout()
        figures.append((file, fig, ax, sm))

    return figures


def _demo() -> None:
    points = pd.DataFrame(
        {
            "file": ["day-1.gpx", "day-1.gpx", "day-2.gpx", "day-2.gpx"],
            "lon": [2.3, 2.4, 2.5, 2.6],
            "lat": [48.8, 48.9, 49.0, 49.1],
        }
    )
    route_gdf = routes_gdf_from_points(points)
    sampled_points = points.assign(temperature_c=[20.0, 21.0, 22.0, 23.0])
    segments = _colored_segments_gdf(sampled_points)
    assert len(route_gdf) == 2
    assert route_gdf.crs.to_string() == "EPSG:4326"
    assert len(segments) == 2
    assert len(plot_daily_temperature_route_figures_on_basemap(sampled_points)) == 2


if __name__ == "__main__":
    _demo()
    print("ok")
