from pathlib import Path
import cdsapi


def download_era5_single_levels(request: dict, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    client = cdsapi.Client()
    client.retrieve(
        "reanalysis-era5-single-levels",
        request,
        str(output_path),
    )
    return output_path
