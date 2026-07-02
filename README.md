# Tour de Paris from Space

This project explores one simple question inspired by the summer 2026 heatwave:

**If the Team Rynkeby Tour de Paris route had been ridden in different historical years, which year would have been the best in terms of absolute temperature alone?**

The analysis ignores rain, wind, and other comfort or safety factors. It focuses only on **air temperature along the route**.

## Background

[**Team Rynkeby**](https://www.team-rynkeby.com/) is a charity cycling project that raises money for children with serious illnesses. This repository looks at the 2026 **Team Espoo** route to Paris and asks how hot that same trip would likely have felt in different summers.

## Data

The project combines two main data sources:

- **GPX route files** for the 7 riding days (`data/day-1.gpx` … `data/day-7.gpx`)
- **ERA5 hourly reanalysis data** for **2 m air temperature (`t2m`)** over the route area

Because the GPX tracks do not contain timestamps, the project builds a **synthetic riding schedule** from route distance plus simple assumptions:

- each stage starts at **06:45**
- riding time is based on an assumed average speed
- breaks are inserted every **25 km**

This makes it possible to sample hourly ERA5 temperatures at the rider’s approximate place and time.

## Historical comparison

The main historical analysis uses the same trip window each year, for **1985–2025**, and samples temperature directly along the route. From that, the project produces:

- route-temperature profiles
- static and animated maps
- yearly ranking tables
- best-year vs worst-year comparisons

The goal is not to estimate the “best” year in a general sense, but the best year **specifically for heat exposure on this route**.

## Install

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
uv sync
```
If you want to run the notebooks, make sure you also have:

- a valid CDS API configuration in `~/.cdsapirc`
- the required Copernicus / Climate Data Store licenses accepted for ERA5 downloads

## Project structure

- `notebooks/` — step-by-step analysis, download, sampling, plotting, animation
- `src/` — reusable helpers for timing, ERA5 requests/downloads, sampling, metrics, and visualization
- `data/processed/` — derived route tables and sampled temperatures
- `outputs/` — exported figures and animations

## Core idea

In short: this repo treats the Team Rynkeby route as fixed, moves the same ride through many historical summers, and asks:

**When would this trip have been coolest, purely in terms of temperature?**

## Example animations

### Full historical comparison (1985–2025)

[Open the GIF](outputs/1985-2025/animations/1985-2025_all-days_ride-hours_grid.gif) · [Open the MP4](outputs/1985-2025/animations/1985-2025_all-days_ride-hours_grid.mp4)

![Full historical comparison](outputs/1985-2025/animations/1985-2025_all-days_ride-hours_grid.gif)

### Best vs worst years

[Open the GIF](outputs/best-vs-worst_1990-2004_vs_1989-2010/animations/2000_1990_1998_1996_2004_1991_1995_2010_2006_1989_best-vs-worst_heat-score_grid.gif) · [Open the MP4](outputs/best-vs-worst_1990-2004_vs_1989-2010/animations/2000_1990_1998_1996_2004_1991_1995_2010_2006_1989_best-vs-worst_heat-score_grid.mp4)

![Best vs worst years](outputs/best-vs-worst_1990-2004_vs_1989-2010/animations/2000_1990_1998_1996_2004_1991_1995_2010_2006_1989_best-vs-worst_heat-score_grid.gif)

## Final remark

The GPX files shown here are placeholders for the planned route. The final recorded GPX tracks will be attached after the trip.
