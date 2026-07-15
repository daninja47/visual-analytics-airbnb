"""Download the Amsterdam Inside Airbnb release used by this project.

Source: https://insideairbnb.com/get-the-data/ (Amsterdam, 2026-06-15 release, CC0)
"""

import gzip
import shutil
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import APP_COLUMNS  # noqa: E402

RELEASE_DATE = "2026-06-15"
BASE_URL = f"https://data.insideairbnb.com/the-netherlands/north-holland/amsterdam/{RELEASE_DATE}"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

FILES = {
    "listings.csv.gz": f"{BASE_URL}/data/listings.csv.gz",
    "neighbourhoods.geojson": f"{BASE_URL}/visualisations/neighbourhoods.geojson",
}


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in FILES.items():
        dest = RAW_DIR / filename
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)

    gz_path = RAW_DIR / "listings.csv.gz"
    csv_path = RAW_DIR / "listings.csv"
    with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Extracted {csv_path}")

    app_csv_path = RAW_DIR / "listings_app.csv"
    pd.read_csv(csv_path, usecols=APP_COLUMNS, low_memory=False).to_csv(app_csv_path, index=False)
    print(f"Wrote trimmed {app_csv_path} ({app_csv_path.stat().st_size / 1e6:.1f} MB) for app.py/shinylive")


if __name__ == "__main__":
    download()
