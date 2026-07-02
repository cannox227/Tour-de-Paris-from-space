from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import math
from pathlib import Path
from urllib.request import urlopen

import contextily as cx
import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
import pandas as pd
from PIL import Image
from shapely.geometry import box
import xarray as xr

from era5_visualization import temperature_celsius, time_coord_name


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FLAG_CACHE_DIR = PROJECT_ROOT / "data" / "media" / "flags"
COUNTRIES_GEOJSON_URL = "https://raw.githubusercontent.com/johan/world.geo.json/master/countries.geo.json"
COUNTRY_FLAG_CODE = {
    "France": "fr",
    "Belgium": "be",
    "Luxembourg": "lu",
    "Germany": "de",
    "Netherlands": "nl",
    "Switzerland": "ch",
    "Italy": "it",
    "Spain": "es",
    "United Kingdom": "gb",
    "England": "gb",
    "Wales": "gb-wls",
    "Scotland": "gb-sct",
    "Ireland": "ie",
    "Austria": "at",
}


def _points_for_year(points: pd.DataFrame, target_year: int) -> pd.DataFrame:
    shifted = points.copy()
    shifted["synthetic_time"] = pd.to_datetime(shifted["synthetic_time"]).map(lambda ts: ts.replace(year=target_year))
    return shifted


def _frame_times(
    ds: xr.Dataset,
    sampled_points: pd.DataFrame,
    ride_hours_only: bool,
    target_year: int,
    stage_file: str | None = None,
) -> pd.DatetimeIndex:
    time_name = time_coord_name(ds)
    ds_times = pd.to_datetime(ds[time_name].values)
    ds_times = ds_times[ds_times.year == target_year]

    points = sampled_points.copy()
    points["synthetic_time"] = pd.to_datetime(points["synthetic_time"])
    if stage_file is not None:
        points = points.loc[points["file"] == stage_file]
    points = _points_for_year(points, target_year)

    if not ride_hours_only:
        return pd.DatetimeIndex(ds_times)

    keep = []
    if stage_file is not None:
        start = points["synthetic_time"].min().floor("h")
        end = points["synthetic_time"].max().ceil("h")
        keep = [t for t in ds_times if start <= t <= end]
    else:
        windows = (
            points.groupby("file")
            .agg(start=("synthetic_time", "min"), end=("synthetic_time", "max"))
            .reset_index(drop=True)
        )
        for t in ds_times:
            if any(row.start.floor("h") <= t <= row.end.ceil("h") for row in windows.itertuples()):
                keep.append(t)

    return pd.DatetimeIndex(keep)


def _nearest_rider_point(points: pd.DataFrame, timestamp: pd.Timestamp) -> pd.Series:
    idx = (points["synthetic_time"] - timestamp).abs().idxmin()
    return points.loc[idx]


def _route_bounds(points: pd.DataFrame, pad_deg: float = 0.25) -> tuple[float, float, float, float]:
    return (
        float(points["lon"].min() - pad_deg),
        float(points["lon"].max() + pad_deg),
        float(points["lat"].min() - pad_deg),
        float(points["lat"].max() + pad_deg),
    )


def _countries_gdf(bounds: tuple[float, float, float, float]) -> gpd.GeoDataFrame | None:
    lon_min, lon_max, lat_min, lat_max = bounds
    try:
        countries = gpd.read_file(COUNTRIES_GEOJSON_URL)
        window = gpd.GeoDataFrame(geometry=[box(lon_min, lat_min, lon_max, lat_max)], crs="EPSG:4326")
        hits = countries.to_crs("EPSG:4326").clip(window)
        return hits if not hits.empty else None
    except Exception:
        return None


def _country_boundaries_gdf(bounds: tuple[float, float, float, float]) -> gpd.GeoDataFrame | None:
    countries = _countries_gdf(bounds)
    return countries.boundary if countries is not None else None


def _add_best_worst_title_lines(
    fig,
    best_years: list[int],
    worst_years: list[int],
    *,
    suptitle_y: float,
    title_fontsize: int,
) -> None:
    subtitle_size = max(int(title_fontsize * 0.42), 11)
    fig.text(
        0.5,
        suptitle_y - 0.045,
        f"Best years: {', '.join(str(year) for year in best_years)}",
        ha="center",
        va="top",
        fontsize=subtitle_size,
        fontweight="bold",
        color="#2e8b57",
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "linewidth": 0.8, "boxstyle": "round,pad=0.25"},
    )
    fig.text(
        0.5,
        suptitle_y - 0.085,
        f"Worst years: {', '.join(str(year) for year in worst_years)}",
        ha="center",
        va="top",
        fontsize=subtitle_size,
        fontweight="bold",
        color="#d62728",
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "linewidth": 0.8, "boxstyle": "round,pad=0.25"},
    )


@lru_cache(maxsize=32)
def _flag_image(flag_code: str):
    FLAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    flag_path = FLAG_CACHE_DIR / f"{flag_code}.png"
    try:
        if not flag_path.exists():
            with urlopen(f"https://flagcdn.com/w40/{flag_code}.png", timeout=10) as response:
                flag_path.write_bytes(response.read())
        return Image.open(flag_path).convert("RGBA")
    except Exception:
        return None


def _plot_country_labels(ax, countries: gpd.GeoDataFrame | None, fontsize: int = 13):
    if countries is None or countries.empty or "name" not in countries.columns:
        return
    for row in countries.itertuples():
        pt = row.geometry.representative_point()
        label = row.name
        flag_code = COUNTRY_FLAG_CODE.get(row.name)
        image = _flag_image(flag_code) if flag_code else None
        if image is not None:
            ab = AnnotationBbox(
                OffsetImage(image, zoom=max(fontsize / 28, 0.25)),
                (pt.x, pt.y),
                frameon=True,
                bboxprops={"edgecolor": "#dddddd", "facecolor": "white", "alpha": 0.85, "boxstyle": "round,pad=0.12"},
                zorder=3.6,
            )
            ax.add_artist(ab)
            ax.annotate(
                label,
                (pt.x, pt.y),
                xytext=(0, -16),
                textcoords="offset points",
                fontsize=fontsize,
                fontweight="semibold",
                color="#2b2b2b",
                ha="center",
                va="top",
                zorder=3.7,
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "boxstyle": "round,pad=0.18"},
            )
        else:
            ax.text(
                pt.x,
                pt.y,
                label,
                fontsize=fontsize,
                fontweight="semibold",
                color="#2b2b2b",
                ha="center",
                va="center",
                zorder=3.5,
                bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none", "boxstyle": "round,pad=0.2"},
            )


def _plot_route_overlay(ax, points: pd.DataFrame, multicolor_route: bool = True):
    if points.empty:
        return
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756", "#72b7b2", "#b279a2", "#ff9da6", "#9d755d"]
    for i, (_, group) in enumerate(points.groupby("file", sort=True)):
        color = colors[i % len(colors)] if multicolor_route else "white"
        (route_line,) = ax.plot(
            group["lon"],
            group["lat"],
            color=color,
            linewidth=2.6,
            alpha=0.97,
            zorder=4,
        )
        route_line.set_path_effects([pe.Stroke(linewidth=4.1, foreground="black", alpha=0.35), pe.Normal()])


def animate_temperature_map(
    ds: xr.Dataset,
    sampled_points: pd.DataFrame,
    output_path: str | Path,
    ride_hours_only: bool = True,
    stage_file: str | None = None,
    target_year: int | None = None,
    show_route: bool = True,
    show_rider: bool = True,
    show_basemap: bool = True,
    fps: int = 4,
    cmap: str = "magma",
    crop_to_route: bool = True,
    pad_deg: float = 0.25,
    figure_title: str | None = None,
    title_fontsize: int = 16,
    rider_size: int = 110,
    raster_alpha: float = 0.72,
    colorbar_tick_fontsize: int = 14,
    colorbar_label_fontsize: int = 16,
    colorbar_line_width: float = 1.4,
    colorbar_tick_length: float = 6,
    suptitle_y: float = 1.0,
    top_margin: float = 0.9,
    show_country_borders: bool = True,
    show_country_labels: bool = False,
    country_label_fontsize: int = 13,
    multicolor_route: bool = True,
    dpi: int = 200,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    time_name = time_coord_name(ds)
    temp_c = temperature_celsius(ds)

    points = sampled_points.copy()
    points["synthetic_time"] = pd.to_datetime(points["synthetic_time"])
    if stage_file is not None:
        points = points.loc[points["file"] == stage_file].copy()
    target_year = target_year or int(points["synthetic_time"].dt.year.iloc[0])
    points = _points_for_year(points, target_year)

    frame_times = _frame_times(ds, points, ride_hours_only=ride_hours_only, target_year=target_year)
    if len(frame_times) == 0:
        raise ValueError(f"No frame times selected for animation year {target_year}.")

    lon_min, lon_max, lat_min, lat_max = _route_bounds(points, pad_deg=pad_deg)
    countries = _countries_gdf((lon_min, lon_max, lat_min, lat_max)) if (show_country_borders or show_country_labels) else None
    country_boundaries = countries.boundary if countries is not None and show_country_borders else None

    fig, ax = plt.subplots(figsize=(8, 9.5))
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.02, top=top_margin)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f7f7f7")

    first = temp_c.sel({time_name: frame_times[0]})
    mesh = ax.pcolormesh(
        first.longitude,
        first.latitude,
        first,
        shading="auto",
        cmap=cmap,
        vmin=float(temp_c.min()),
        vmax=float(temp_c.max()),
        alpha=raster_alpha,
        zorder=2,
    )
    cbar = fig.colorbar(mesh, ax=ax, label="Temperature (°C)", shrink=0.68, pad=0.015, fraction=0.05)
    cbar.outline.set_linewidth(colorbar_line_width)
    cbar.ax.tick_params(labelsize=colorbar_tick_fontsize, width=colorbar_line_width, length=colorbar_tick_length)
    cbar.set_label("Temperature (°C)", fontsize=colorbar_label_fontsize, fontweight="semibold")

    if crop_to_route:
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)

    if show_basemap:
        cx.add_basemap(
            ax,
            crs="EPSG:4326",
            source=cx.providers.CartoDB.VoyagerNoLabels,
            attribution=False,
        )

    if country_boundaries is not None:
        country_boundaries.plot(ax=ax, color="none", edgecolor="#222222", linewidth=1.1, alpha=0.7, zorder=3)
    if show_country_labels:
        _plot_country_labels(ax, countries, fontsize=country_label_fontsize)

    if show_route and not points.empty:
        _plot_route_overlay(ax, points, multicolor_route=multicolor_route)

    rider = None
    if show_rider and not points.empty:
        rider = ax.scatter([], [], s=rider_size, color="#ffcc00", edgecolor="black", linewidth=0.8, zorder=5)

    ax.set_axis_off()
    ax.set_aspect("equal")

    title_prefix = figure_title or (stage_file.replace(".gpx", "") if stage_file else "all days")

    def update(frame_time):
        da = temp_c.sel({time_name: frame_time})
        mesh.set_array(da.values.ravel())
        ax.set_title(
            f"{title_prefix} — {pd.Timestamp(frame_time):%Y-%m-%d %H:%M}",
            fontsize=title_fontsize,
            fontweight="semibold",
            pad=12,
            y=suptitle_y,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "linewidth": 0.8, "boxstyle": "round,pad=0.35"},
        )

        artists = [mesh]
        if rider is not None:
            p = _nearest_rider_point(points, pd.Timestamp(frame_time))
            rider.set_offsets([[p["lon"], p["lat"]]])
            artists.append(rider)
        return tuple(artists)

    anim = FuncAnimation(fig, update, frames=frame_times, interval=1000 / fps, blit=False)

    if output_path.suffix.lower() == ".gif":
        anim.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        anim.save(output_path, writer=FFMpegWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    return output_path


def animate_temperature_comparison_grid(
    ds: xr.Dataset,
    sampled_points: pd.DataFrame,
    years: list[int],
    output_path: str | Path,
    ride_hours_only: bool = True,
    stage_file: str | None = None,
    show_route: bool = True,
    show_rider: bool = True,
    show_basemap: bool = True,
    fps: int = 4,
    cmap: str = "magma",
    crop_to_route: bool = True,
    pad_deg: float = 0.25,
    ncols: int = 2,
    figure_title: str | None = None,
    title_fontsize: int = 20,
    panel_title_fontsize: int = 14,
    panel_title_y: float = 1.03,
    rider_size: int = 110,
    raster_alpha: float = 0.72,
    colorbar_tick_fontsize: int = 14,
    colorbar_label_fontsize: int = 16,
    colorbar_line_width: float = 1.4,
    colorbar_tick_length: float = 6,
    suptitle_y: float = 0.98,
    top_margin: float = 0.88,
    show_country_borders: bool = True,
    show_country_labels: bool = False,
    country_label_fontsize: int = 13,
    multicolor_route: bool = True,
    dpi: int = 200,
    title_best_years: list[int] | None = None,
    title_worst_years: list[int] | None = None,
) -> Path:
    if not years:
        raise ValueError("years must not be empty")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    time_name = time_coord_name(ds)
    temp_c = temperature_celsius(ds)

    base_points = sampled_points.copy()
    base_points["synthetic_time"] = pd.to_datetime(base_points["synthetic_time"])
    if stage_file is not None:
        base_points = base_points.loc[base_points["file"] == stage_file].copy()

    year_points = {year: _points_for_year(base_points, year) for year in years}
    year_frames = {
        year: _frame_times(ds, base_points, ride_hours_only=ride_hours_only, target_year=year, stage_file=stage_file)
        for year in years
    }
    frame_count = min(len(frames) for frames in year_frames.values())
    if frame_count == 0:
        raise ValueError("No frame times selected for comparison grid.")

    lon_min, lon_max, lat_min, lat_max = _route_bounds(base_points, pad_deg=pad_deg)
    countries = _countries_gdf((lon_min, lon_max, lat_min, lat_max)) if (show_country_borders or show_country_labels) else None
    country_boundaries = countries.boundary if countries is not None and show_country_borders else None
    nrows = math.ceil(len(years) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8.2 * ncols, 7.0 * nrows))
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.02, top=top_margin, wspace=0.02, hspace=0.04)
    fig.patch.set_facecolor("white")
    axes = [axes] if len(years) == 1 else axes.ravel()

    meshes = {}
    riders = {}
    active_axes = axes[: len(years)]
    vmin = float(temp_c.min())
    vmax = float(temp_c.max())

    for ax, year in zip(active_axes, years):
        first = temp_c.sel({time_name: year_frames[year][0]})
        mesh = ax.pcolormesh(
            first.longitude,
            first.latitude,
            first,
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=raster_alpha,
            zorder=2,
        )
        meshes[year] = mesh

        if crop_to_route:
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)

        if show_basemap:
            cx.add_basemap(
                ax,
                crs="EPSG:4326",
                source=cx.providers.CartoDB.VoyagerNoLabels,
                attribution=False,
            )

        if country_boundaries is not None:
            country_boundaries.plot(ax=ax, color="none", edgecolor="#222222", linewidth=1.1, alpha=0.7, zorder=3)
        if show_country_labels:
            _plot_country_labels(ax, countries, fontsize=country_label_fontsize)

        if show_route and not year_points[year].empty:
            _plot_route_overlay(ax, year_points[year], multicolor_route=multicolor_route)

        rider = None
        if show_rider and not year_points[year].empty:
            rider = ax.scatter([], [], s=rider_size, color="#ffcc00", edgecolor="black", linewidth=0.8, zorder=5)
        riders[year] = rider

        ax.set_facecolor("#f7f7f7")
        ax.set_axis_off()
        ax.set_aspect("equal")

    for ax in axes[len(years):]:
        ax.remove()

    cbar = fig.colorbar(meshes[years[0]], ax=active_axes, label="Temperature (°C)", shrink=0.8, pad=0.01, fraction=0.028)
    cbar.outline.set_linewidth(colorbar_line_width)
    cbar.ax.tick_params(labelsize=colorbar_tick_fontsize, width=colorbar_line_width, length=colorbar_tick_length)
    cbar.set_label("Temperature (°C)", fontsize=colorbar_label_fontsize, fontweight="semibold")

    if title_best_years and title_worst_years:
        _add_best_worst_title_lines(
            fig,
            title_best_years,
            title_worst_years,
            suptitle_y=suptitle_y,
            title_fontsize=title_fontsize,
        )

    title_prefix = figure_title or (stage_file.replace(".gpx", "") if stage_file else "all days")

    def update(frame_idx):
        artists = []
        for year, ax in zip(years, active_axes):
            frame_time = year_frames[year][frame_idx]
            da = temp_c.sel({time_name: frame_time})
            meshes[year].set_array(da.values.ravel())
            ax.set_title(
                f"{year} · {pd.Timestamp(frame_time):%b %d %H:%M}",
                fontsize=panel_title_fontsize,
                fontweight="semibold",
                pad=10,
                y=panel_title_y,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "linewidth": 0.8, "boxstyle": "round,pad=0.3"},
            )
            artists.append(meshes[year])
            if riders[year] is not None:
                p = _nearest_rider_point(year_points[year], pd.Timestamp(frame_time))
                riders[year].set_offsets([[p["lon"], p["lat"]]])
                artists.append(riders[year])
        fig.suptitle(title_prefix, fontsize=title_fontsize, fontweight="bold", y=suptitle_y)
        return tuple(artists)

    anim = FuncAnimation(fig, update, frames=range(frame_count), interval=1000 / fps, blit=False)

    if output_path.suffix.lower() == ".gif":
        anim.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        anim.save(output_path, writer=FFMpegWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    return output_path


def animate_group_average_comparison(
    ds: xr.Dataset,
    sampled_points: pd.DataFrame,
    best_years: list[int],
    worst_years: list[int],
    output_path: str | Path,
    ride_hours_only: bool = True,
    stage_file: str | None = None,
    show_route: bool = True,
    show_rider: bool = True,
    show_basemap: bool = True,
    fps: int = 4,
    cmap: str = "magma",
    crop_to_route: bool = True,
    pad_deg: float = 0.25,
    figure_title: str | None = None,
    title_fontsize: int = 20,
    panel_title_fontsize: int = 14,
    panel_title_y: float = 1.03,
    rider_size: int = 110,
    raster_alpha: float = 0.72,
    colorbar_tick_fontsize: int = 14,
    colorbar_label_fontsize: int = 16,
    colorbar_line_width: float = 1.4,
    colorbar_tick_length: float = 6,
    suptitle_y: float = 0.98,
    top_margin: float = 0.88,
    show_country_borders: bool = True,
    show_country_labels: bool = False,
    country_label_fontsize: int = 13,
    multicolor_route: bool = True,
    dpi: int = 200,
) -> Path:
    if not best_years or not worst_years:
        raise ValueError("best_years and worst_years must not be empty")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    time_name = time_coord_name(ds)
    temp_c = temperature_celsius(ds)

    base_points = sampled_points.copy()
    base_points["synthetic_time"] = pd.to_datetime(base_points["synthetic_time"])
    if stage_file is not None:
        base_points = base_points.loc[base_points["file"] == stage_file].copy()

    best_frames = {year: _frame_times(ds, base_points, ride_hours_only=ride_hours_only, target_year=year, stage_file=stage_file) for year in best_years}
    worst_frames = {year: _frame_times(ds, base_points, ride_hours_only=ride_hours_only, target_year=year, stage_file=stage_file) for year in worst_years}
    frame_count = min(min(len(v) for v in best_frames.values()), min(len(v) for v in worst_frames.values()))
    if frame_count == 0:
        raise ValueError("No frame times selected for group average comparison.")

    lon_min, lon_max, lat_min, lat_max = _route_bounds(base_points, pad_deg=pad_deg)
    countries = _countries_gdf((lon_min, lon_max, lat_min, lat_max)) if (show_country_borders or show_country_labels) else None
    country_boundaries = countries.boundary if countries is not None and show_country_borders else None
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.5))
    fig.subplots_adjust(left=0.02, right=0.95, bottom=0.02, top=top_margin, wspace=0.03)
    fig.patch.set_facecolor("white")

    vmin = float(temp_c.min())
    vmax = float(temp_c.max())
    panels = [("Best 5 average", best_years, best_frames), ("Worst 5 average", worst_years, worst_frames)]
    meshes = {}
    riders = {}
    route_points = _points_for_year(base_points, best_years[0])

    for ax, (label, years, frames_by_year) in zip(axes, panels):
        first_stack = xr.concat([temp_c.sel({time_name: frames_by_year[year][0]}) for year in years], dim="group_year")
        mean_first = first_stack.mean(dim="group_year")
        mesh = ax.pcolormesh(
            mean_first.longitude,
            mean_first.latitude,
            mean_first,
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            alpha=raster_alpha,
            zorder=2,
        )
        meshes[label] = mesh
        if crop_to_route:
            ax.set_xlim(lon_min, lon_max)
            ax.set_ylim(lat_min, lat_max)
        if show_basemap:
            cx.add_basemap(ax, crs="EPSG:4326", source=cx.providers.CartoDB.VoyagerNoLabels, attribution=False)
        if country_boundaries is not None:
            country_boundaries.plot(ax=ax, color="none", edgecolor="#222222", linewidth=1.1, alpha=0.7, zorder=3)
        if show_country_labels:
            _plot_country_labels(ax, countries, fontsize=country_label_fontsize)
        if show_route and not route_points.empty:
            _plot_route_overlay(ax, route_points, multicolor_route=multicolor_route)
        rider = None
        if show_rider and not route_points.empty:
            rider = ax.scatter([], [], s=rider_size, color="#ffcc00", edgecolor="black", linewidth=0.8, zorder=5)
        riders[label] = rider
        ax.set_facecolor("#f7f7f7")
        ax.set_axis_off()
        ax.set_aspect("equal")

    cbar = fig.colorbar(meshes["Best 5 average"], ax=axes, label="Temperature (°C)", shrink=0.82, pad=0.01, fraction=0.03)
    cbar.outline.set_linewidth(colorbar_line_width)
    cbar.ax.tick_params(labelsize=colorbar_tick_fontsize, width=colorbar_line_width, length=colorbar_tick_length)
    cbar.set_label("Temperature (°C)", fontsize=colorbar_label_fontsize, fontweight="semibold")

    _add_best_worst_title_lines(
        fig,
        best_years,
        worst_years,
        suptitle_y=suptitle_y,
        title_fontsize=title_fontsize,
    )

    title_prefix = figure_title or "Best vs worst average weather"

    def update(frame_idx):
        artists = []
        frame_time = best_frames[best_years[0]][frame_idx]
        for ax, (label, years, frames_by_year) in zip(axes, panels):
            stack = xr.concat([temp_c.sel({time_name: frames_by_year[year][frame_idx]}) for year in years], dim="group_year")
            mean_da = stack.mean(dim="group_year")
            meshes[label].set_array(mean_da.values.ravel())
            ax.set_title(
                f"{label} · {pd.Timestamp(frame_time):%b %d %H:%M}",
                fontsize=panel_title_fontsize,
                fontweight="semibold",
                pad=10,
                y=panel_title_y,
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#dddddd", "linewidth": 0.8, "boxstyle": "round,pad=0.3"},
            )
            artists.append(meshes[label])
            if riders[label] is not None:
                p = _nearest_rider_point(route_points, pd.Timestamp(frame_time))
                riders[label].set_offsets([[p["lon"], p["lat"]]])
                artists.append(riders[label])
        fig.suptitle(title_prefix, fontsize=title_fontsize, fontweight="bold", y=suptitle_y)
        return tuple(artists)

    anim = FuncAnimation(fig, update, frames=range(frame_count), interval=1000 / fps, blit=False)
    if output_path.suffix.lower() == ".gif":
        anim.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        anim.save(output_path, writer=FFMpegWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return output_path
