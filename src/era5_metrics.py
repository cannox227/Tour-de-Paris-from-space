from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from era5_sample import sample_temperature_to_points


def shift_points_to_year(
    points_df: pd.DataFrame,
    target_year: int,
    time_col: str = "synthetic_time",
) -> pd.DataFrame:
    shifted = points_df.copy()
    shifted[time_col] = pd.to_datetime(shifted[time_col]).map(lambda ts: ts.replace(year=target_year))
    shifted["year"] = target_year
    return shifted


def sample_temperature_for_years(
    ds: xr.Dataset,
    template_points_df: pd.DataFrame,
    years: list[int],
    var_name: str = "t2m",
    time_col: str = "synthetic_time",
) -> pd.DataFrame:
    frames = []
    for year in years:
        shifted = shift_points_to_year(template_points_df, year, time_col=time_col)
        frames.append(sample_temperature_to_points(ds, shifted, var_name=var_name, time_col=time_col))
    return pd.concat(frames, ignore_index=True)


def route_temperature_segments(
    sampled_points: pd.DataFrame,
    time_col: str = "synthetic_time",
) -> pd.DataFrame:
    rows = []
    sort_cols = [c for c in ["year", "file", time_col] if c in sampled_points.columns]

    for keys, group in sampled_points.sort_values(sort_cols).groupby([c for c in ["year", "file"] if c in sampled_points.columns], sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_map = dict(zip([c for c in ["year", "file"] if c in sampled_points.columns], keys))

        group = group.reset_index(drop=True)
        if len(group) < 2:
            continue

        for i in range(len(group) - 1):
            a = group.iloc[i]
            b = group.iloc[i + 1]
            duration_h = (pd.Timestamp(b[time_col]) - pd.Timestamp(a[time_col])).total_seconds() / 3600
            if duration_h <= 0:
                continue
            rows.append(
                {
                    **key_map,
                    "start_time": pd.Timestamp(a[time_col]),
                    "end_time": pd.Timestamp(b[time_col]),
                    "duration_h": duration_h,
                    "temperature_c": (float(a["temperature_c"]) + float(b["temperature_c"])) / 2,
                    "distance_km": float(b.get("distance_km", a.get("distance_km", 0.0))) - float(a.get("distance_km", 0.0)),
                }
            )

    return pd.DataFrame(rows)


def yearly_temperature_metrics(
    sampled_points: pd.DataFrame,
    thresholds_c: tuple[int, ...] = (25, 28, 30, 35),
    time_col: str = "synthetic_time",
) -> pd.DataFrame:
    if "year" not in sampled_points.columns:
        raise KeyError("sampled_points must include a 'year' column")

    segments = route_temperature_segments(sampled_points, time_col=time_col)
    rows = []

    for year, year_points in sampled_points.groupby("year", sort=True):
        year_segments = segments.loc[segments["year"] == year].copy()
        if year_segments.empty:
            continue

        total_duration_h = float(year_segments["duration_h"].sum())
        stage_mean = (
            year_segments.groupby("file", as_index=False)
            .apply(lambda g: pd.Series({"temp_mean_c": (g["temperature_c"] * g["duration_h"]).sum() / g["duration_h"].sum()}), include_groups=False)
            .reset_index(drop=True)
        )
        stage_max = year_points.groupby("file", as_index=False)["temperature_c"].max()
        start_points = year_points.sort_values(["file", time_col]).groupby("file", as_index=False).first()
        finish_points = year_points.sort_values(["file", time_col]).groupby("file", as_index=False).last()

        row = {
            "year": int(year),
            "total_duration_h": total_duration_h,
            "temp_mean_c": float((year_segments["temperature_c"] * year_segments["duration_h"]).sum() / total_duration_h),
            "temp_median_c": float(year_points["temperature_c"].median()),
            "temp_min_c": float(year_points["temperature_c"].min()),
            "temp_max_c": float(year_points["temperature_c"].max()),
            "start_temp_mean_c": float(start_points["temperature_c"].mean()),
            "finish_temp_mean_c": float(finish_points["temperature_c"].mean()),
            "hottest_stage_mean_c": float(stage_mean["temp_mean_c"].max()),
            "hottest_stage_max_c": float(stage_max["temperature_c"].max()),
        }

        for threshold in thresholds_c:
            mask = year_segments["temperature_c"] >= threshold
            row[f"hours_ge_{threshold}c"] = float(year_segments.loc[mask, "duration_h"].sum())
            row[f"degree_hours_above_{threshold}c"] = float(
                ((year_segments["temperature_c"] - threshold).clip(lower=0) * year_segments["duration_h"]).sum()
            )

        row["heat_score"] = float(
            row["temp_mean_c"]
            + 0.8 * row.get("hours_ge_28c", 0.0)
            + 1.5 * row.get("hours_ge_30c", 0.0)
            + 0.3 * row.get("degree_hours_above_25c", 0.0)
            + 0.5 * max(row["temp_max_c"] - 32.0, 0.0)
        )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("year").reset_index(drop=True)


def best_and_worst_years(
    metrics_df: pd.DataFrame,
    metric: str,
    n: int = 5,
    ascending: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ranked = metrics_df.sort_values(metric, ascending=ascending)
    return ranked.head(n).reset_index(drop=True), ranked.tail(n).sort_values(metric, ascending=False).reset_index(drop=True)


def plot_yearly_metric_trend(metrics_df: pd.DataFrame, metric: str, ax=None, title: str | None = None):
    ax = ax or plt.gca()
    ax.plot(metrics_df["year"], metrics_df[metric], marker="o", linewidth=1.8)
    ax.set_xlabel("Year")
    ax.set_ylabel(metric)
    ax.set_title(title or metric.replace("_", " "))
    ax.grid(alpha=0.3)
    return ax


def combined_best_worst_years(
    metrics_df: pd.DataFrame,
    metric: str,
    n: int = 5,
    ascending: bool = True,
) -> pd.DataFrame:
    best, worst = best_and_worst_years(metrics_df, metric=metric, n=n, ascending=ascending)
    best = best.assign(group="best")
    worst = worst.assign(group="worst")
    return pd.concat([best, worst], ignore_index=True)


def plot_best_worst_bars(
    metrics_df: pd.DataFrame,
    metric: str,
    n: int = 5,
    ascending: bool = True,
    ax=None,
    title: str | None = None,
):
    ax = ax or plt.gca()
    ranked = combined_best_worst_years(metrics_df, metric=metric, n=n, ascending=ascending)
    ranked = ranked.assign(label=ranked["year"].astype(str) + " (" + ranked["group"] + ")")
    colors = ranked["group"].map({"best": "#2e8b57", "worst": "#c44e52"})
    ax.barh(ranked["label"], ranked[metric], color=colors)
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_title(title or f"Best and worst years by {metric}")
    ax.grid(axis="x", alpha=0.25)
    return ax


def plot_metric_scatter(
    metrics_df: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    highlight_years: list[int] | None = None,
    ax=None,
    title: str | None = None,
):
    ax = ax or plt.gca()
    scatter = ax.scatter(
        metrics_df[x_metric],
        metrics_df[y_metric],
        c=metrics_df.get("heat_score", metrics_df[y_metric]),
        cmap="magma_r",
        s=40,
        alpha=0.8,
    )
    highlight_years = highlight_years or []
    highlight = metrics_df.loc[metrics_df["year"].isin(highlight_years)]
    if not highlight.empty:
        ax.scatter(highlight[x_metric], highlight[y_metric], s=80, facecolor="none", edgecolor="black", linewidth=1.2)
        for row in highlight.itertuples():
            ax.annotate(str(row.year), (getattr(row, x_metric), getattr(row, y_metric)), xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel(x_metric)
    ax.set_ylabel(y_metric)
    ax.set_title(title or f"{y_metric} vs {x_metric}")
    ax.grid(alpha=0.25)
    return scatter


def add_trip_distance(sampled_points: pd.DataFrame) -> pd.DataFrame:
    out = sampled_points.copy()
    files = sorted(out["file"].unique())
    stage_lengths = (
        out.groupby("file", sort=True)["distance_km"].max().reindex(files).fillna(0.0)
    )
    offsets = stage_lengths.shift(fill_value=0.0).cumsum() - stage_lengths.shift(fill_value=0.0)
    offset_map = offsets.to_dict()
    out["trip_distance_km"] = out["file"].map(offset_map).astype(float) + out["distance_km"].astype(float)
    return out


def plot_best_worst_route_profiles(
    sampled_points: pd.DataFrame,
    best_years: list[int],
    worst_years: list[int],
    ax=None,
    title: str = "Route temperature profiles: best vs worst years",
):
    ax = ax or plt.gca()
    prof = add_trip_distance(sampled_points)
    for year in best_years:
        year_points = prof.loc[prof["year"] == year]
        ax.plot(year_points["trip_distance_km"], year_points["temperature_c"], color="#2e8b57", alpha=0.25, linewidth=1)
    for year in worst_years:
        year_points = prof.loc[prof["year"] == year]
        ax.plot(year_points["trip_distance_km"], year_points["temperature_c"], color="#c44e52", alpha=0.25, linewidth=1)

    best_mean = prof.loc[prof["year"].isin(best_years)].groupby("trip_distance_km", as_index=False)["temperature_c"].mean()
    worst_mean = prof.loc[prof["year"].isin(worst_years)].groupby("trip_distance_km", as_index=False)["temperature_c"].mean()
    ax.plot(best_mean["trip_distance_km"], best_mean["temperature_c"], color="#2e8b57", linewidth=3, label="Best 5 mean")
    ax.plot(worst_mean["trip_distance_km"], worst_mean["temperature_c"], color="#c44e52", linewidth=3, label="Worst 5 mean")
    ax.set_xlabel("Trip distance (km)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    return ax


def plot_best_minus_worst_difference(
    sampled_points: pd.DataFrame,
    best_years: list[int],
    worst_years: list[int],
    ax=None,
    title: str = "Worst minus best route temperature difference",
):
    ax = ax or plt.gca()
    prof = add_trip_distance(sampled_points)
    best_mean = prof.loc[prof["year"].isin(best_years)].groupby("trip_distance_km", as_index=False)["temperature_c"].mean()
    worst_mean = prof.loc[prof["year"].isin(worst_years)].groupby("trip_distance_km", as_index=False)["temperature_c"].mean()
    diff = worst_mean.merge(best_mean, on="trip_distance_km", suffixes=("_worst", "_best"))
    diff["temperature_diff_c"] = diff["temperature_c_worst"] - diff["temperature_c_best"]
    ax.fill_between(diff["trip_distance_km"], 0, diff["temperature_diff_c"], color="#f08a5d", alpha=0.35)
    ax.plot(diff["trip_distance_km"], diff["temperature_diff_c"], color="#c44e52", linewidth=2.5)
    ax.axhline(0, color="#444444", linewidth=1)
    ax.set_xlabel("Trip distance (km)")
    ax.set_ylabel("Worst - best (°C)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    return ax


def plot_stage_temperature_stripes(
    sampled_points: pd.DataFrame,
    ax=None,
    title: str = "Warming stripes by year and stage",
    cmap: str = "magma_r",
):
    ax = ax or plt.gca()
    stage_mean = (
        sampled_points.groupby(["year", "file"], as_index=False)["temperature_c"].mean()
        .assign(stage=lambda df: df["file"].str.replace(".gpx", "", regex=False))
    )
    pivot = stage_mean.pivot(index="year", columns="stage", values="temperature_c").sort_index()
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap=cmap)
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_xlabel("Stage")
    ax.set_ylabel("Year")
    return im


def _demo() -> None:
    ds = xr.Dataset(
        {
            "t2m": (
                ("valid_time", "latitude", "longitude"),
                [
                    [[273.15]],
                    [[274.15]],
                    [[275.15]],
                    [[276.15]],
                ],
            )
        },
        coords={
            "valid_time": pd.to_datetime(["1990-07-05 06:45", "1990-07-05 07:45", "1991-07-05 06:45", "1991-07-05 07:45"]),
            "latitude": [48.8],
            "longitude": [2.3],
        },
    )
    points = pd.DataFrame(
        {
            "file": ["day-1.gpx", "day-1.gpx"],
            "lat": [48.8, 48.8],
            "lon": [2.3, 2.3],
            "distance_km": [0.0, 10.0],
            "synthetic_time": pd.to_datetime(["2025-07-05 06:45", "2025-07-05 07:45"]),
        }
    )
    sampled = sample_temperature_for_years(ds, points, [1990, 1991])
    sampled["file"] = "day-1.gpx"
    metrics = yearly_temperature_metrics(sampled)
    best, worst = best_and_worst_years(metrics, "temp_mean_c", n=1, ascending=True)
    combined = combined_best_worst_years(metrics, "temp_mean_c", n=1, ascending=True)
    assert sampled["year"].nunique() == 2
    assert len(route_temperature_segments(sampled)) == 2
    assert len(metrics) == 2
    assert int(best.iloc[0]["year"]) == 1990
    assert int(worst.iloc[0]["year"]) == 1991
    assert set(combined["group"]) == {"best", "worst"}
    assert "trip_distance_km" in add_trip_distance(sampled).columns


if __name__ == "__main__":
    _demo()
    print("ok")
