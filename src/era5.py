from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Era5Request:
    start: pd.Timestamp
    end: pd.Timestamp
    north: float
    west: float
    south: float
    east: float

    @property
    def dates(self) -> list[str]:
        return pd.date_range(self.start.normalize(), self.end.normalize(), freq="D").strftime("%Y-%m-%d").tolist()

    @property
    def years(self) -> list[str]:
        return sorted({d[:4] for d in self.dates})

    @property
    def months(self) -> list[str]:
        return sorted({d[5:7] for d in self.dates})

    @property
    def days(self) -> list[str]:
        return sorted({d[8:10] for d in self.dates})

    @property
    def hours(self) -> list[str]:
        return [f"{h:02d}:00" for h in range(24)]

    @property
    def area(self) -> list[float]:
        return [self.north, self.west, self.south, self.east]


def route_bounds(points: pd.DataFrame, buffer_deg: float = 0.25) -> dict[str, float]:
    return {
        "north": float(points["lat"].max() + buffer_deg),
        "south": float(points["lat"].min() - buffer_deg),
        "east": float(points["lon"].max() + buffer_deg),
        "west": float(points["lon"].min() - buffer_deg),
    }


def timed_extent(points: pd.DataFrame, buffer_deg: float = 0.25) -> Era5Request:
    bounds = route_bounds(points, buffer_deg=buffer_deg)
    return Era5Request(
        start=pd.Timestamp(points["synthetic_time"].min()),
        end=pd.Timestamp(points["synthetic_time"].max()),
        north=bounds["north"],
        west=bounds["west"],
        south=bounds["south"],
        east=bounds["east"],
    )


def cds_hourly_request_dict(req: Era5Request) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": ["2m_temperature"],
        "year": req.years,
        "month": req.months,
        "day": req.days,
        "time": req.hours,
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": req.area,
    }


def cds_hourly_request_dict_for_year_range(
    template_start: pd.Timestamp,
    template_end: pd.Timestamp,
    area: list[float],
    first_year: int,
    last_year: int,
) -> dict:
    dates = pd.date_range(pd.Timestamp(template_start).normalize(), pd.Timestamp(template_end).normalize(), freq="D")
    return {
        "product_type": "reanalysis",
        "variable": ["2m_temperature"],
        "year": [str(year) for year in range(first_year, last_year + 1)],
        "month": sorted({d.strftime("%m") for d in dates}),
        "day": sorted({d.strftime("%d") for d in dates}),
        "time": [f"{h:02d}:00" for h in range(24)],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": area,
    }


def _demo() -> None:
    points = pd.DataFrame(
        {
            "lat": [48.8, 49.0],
            "lon": [2.3, 2.8],
            "synthetic_time": pd.to_datetime(["2026-07-05 06:45", "2026-07-11 18:10"]),
        }
    )
    req = timed_extent(points, buffer_deg=0.1)
    hist = cds_hourly_request_dict_for_year_range(req.start, req.end, req.area, 1985, 2025)
    assert req.start == pd.Timestamp("2026-07-05 06:45")
    assert req.end == pd.Timestamp("2026-07-11 18:10")
    assert cds_hourly_request_dict(req)["variable"] == ["2m_temperature"]
    assert hist["year"][0] == "1985"
    assert hist["year"][-1] == "2025"
    assert hist["day"] == ["05", "06", "07", "08", "09", "10", "11"]


if __name__ == "__main__":
    _demo()
    print("ok")
