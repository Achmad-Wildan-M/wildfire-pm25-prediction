"""Download real wildfire hotspot and atmospheric/weather data for California (2022-09-01 to 2025-12-31).

Sources:
1. NASA FIRMS MODIS annual country CSVs (United States, 2022-2025)
2. Open-Meteo CAMS Air Quality API (hourly pm2_5)
3. Open-Meteo ERA5 Historical Weather API (hourly temperature_2m, relative_humidity_2m, wind_speed_10m, wind_direction_10m)
"""

import concurrent.futures
import gzip
import io
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import numpy as np
import pandas as pd


CA_LAT_MIN, CA_LAT_MAX = 32.5, 42.5
CA_LON_MIN, CA_LON_MAX = -125.0, -114.0
START_DATE = "2022-09-01"
END_DATE = "2025-12-31"

GRID_POINTS = [
    (34.0, -118.25),
    (34.75, -120.0),
    (36.25, -120.0),
    (37.0, -119.25),
    (37.75, -122.25),
    (38.5, -121.5),
    (39.0, -120.0),
    (39.25, -123.0),
    (39.75, -121.5),
    (40.5, -122.25),
]


def fetch_json_with_retry(url: str, retries: int = 4, delay: float = 2.0) -> dict:
    """Fetch JSON from URL with gzip support and exponential backoff retry."""
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "wildfire-pm25-ml-project/1.0",
                    "Accept-Encoding": "gzip",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {exc}") from exc
            wait = delay * attempt
            print(f"  Retry {attempt}/{retries} for {url[:80]}... ({exc}), waiting {wait:.1f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Unreachable retry failure for {url}")


def download_one_firms_year(yr: int, tmp_dir: str) -> pd.DataFrame:
    """Download one year of NASA FIRMS MODIS US CSV via curl --compressed and filter to California."""
    url = f"https://firms.modaps.eosdis.nasa.gov/data/country/modis/{yr}/modis_{yr}_United_States.csv"
    tmp_csv = os.path.join(tmp_dir, f"modis_{yr}_us.csv")
    print(f"Starting download NASA FIRMS MODIS {yr} ...", flush=True)
    for attempt in range(1, 4):
        res = subprocess.run(
            ["curl.exe", "-sS", "-L", "--compressed", "--max-time", "600", "-o", tmp_csv, url],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and os.path.exists(tmp_csv) and os.path.getsize(tmp_csv) > 0:
            break
        print(f"  Retry {attempt}/3 for MODIS {yr}: {res.stderr.strip()}", flush=True)
        time.sleep(3 * attempt)
    else:
        raise RuntimeError(f"Failed to download MODIS {yr} from {url}")

    df_yr = pd.read_csv(tmp_csv)
    df_ca = df_yr[
        (df_yr["latitude"].between(CA_LAT_MIN, CA_LAT_MAX))
        & (df_yr["longitude"].between(CA_LON_MIN, CA_LON_MAX))
        & (df_yr["acq_date"] >= START_DATE)
    ].copy()
    print(f"  Finished MODIS {yr}: {len(df_yr):,} US rows -> {len(df_ca):,} California rows (>= {START_DATE})", flush=True)
    return df_ca


def download_firms_modis(out_path: str) -> pd.DataFrame:
    """Download NASA FIRMS MODIS US CSVs for 2022-2025 in parallel and filter to California >= 2022-09-01."""
    years = [2022, 2023, 2024, 2025]
    with tempfile.TemporaryDirectory() as tmp_dir:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(lambda yr: download_one_firms_year(yr, tmp_dir), years))

    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(out_path, index=False)
    print(f"Saved real FIRMS hotspots to {out_path} ({len(df_all):,} rows)", flush=True)
    return df_all


def download_open_meteo_cams_era5(out_path: str) -> pd.DataFrame:
    """Download Open-Meteo CAMS PM2.5 and ERA5 Weather for 10 California grid points, filtered to 3-hour UTC."""
    point_frames = []
    for idx, (lat, lon) in enumerate(GRID_POINTS, start=1):
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=pm2_5&start_date={START_DATE}&end_date={END_DATE}&timezone=UTC"
        )
        wx_url = (
            f"https://archive-api.open-meteo.com/v1/archive"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m"
            f"&wind_speed_unit=ms&start_date={START_DATE}&end_date={END_DATE}&timezone=UTC"
        )

        print(f"[{idx}/{len(GRID_POINTS)}] Fetching Open-Meteo AQ & ERA5 for ({lat}, {lon}) ...", flush=True)
        aq_data = fetch_json_with_retry(aq_url)
        wx_data = fetch_json_with_retry(wx_url)

        df_aq = pd.DataFrame({
            "timestamp": aq_data["hourly"]["time"],
            "pm25": aq_data["hourly"]["pm2_5"],
        })
        df_wx = pd.DataFrame({
            "timestamp": wx_data["hourly"]["time"],
            "temperature_2m": wx_data["hourly"]["temperature_2m"],
            "relative_humidity_2m": wx_data["hourly"]["relative_humidity_2m"],
            "wind_speed_10m": wx_data["hourly"]["wind_speed_10m"],
            "wind_direction_10m": wx_data["hourly"]["wind_direction_10m"],
        })

        df_pt = pd.merge(df_aq, df_wx, on="timestamp", how="inner")
        df_pt["timestamp"] = pd.to_datetime(df_pt["timestamp"])

        # Filter to 3-hour intervals (00, 03, 06, 09, 12, 15, 18, 21 UTC)
        df_pt = df_pt[df_pt["timestamp"].dt.hour % 3 == 0].copy()

        # Compute meteorological wind_u and wind_v components from speed (m/s) and direction (deg)
        rad = np.radians(df_pt["wind_direction_10m"].astype(float))
        spd = df_pt["wind_speed_10m"].astype(float)
        df_pt["wind_u"] = (-spd * np.sin(rad)).round(3)
        df_pt["wind_v"] = (-spd * np.cos(rad)).round(3)

        df_pt["latitude"] = lat
        df_pt["longitude"] = lon
        df_pt = df_pt[[
            "timestamp", "latitude", "longitude",
            "pm25", "temperature_2m", "relative_humidity_2m", "wind_u", "wind_v"
        ]]
        point_frames.append(df_pt)
        time.sleep(0.3)

    df_all = pd.concat(point_frames, ignore_index=True)
    df_all = df_all.sort_values(["timestamp", "latitude", "longitude"]).reset_index(drop=True)
    df_all.to_csv(out_path, index=False)
    print(f"Saved real CAMS+ERA5 data to {out_path} ({len(df_all):,} rows)", flush=True)
    return df_all


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_dir = os.path.join(base_dir, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    firms_out = os.path.join(raw_dir, "california_firms_hotspots_real.csv")
    cams_out = os.path.join(raw_dir, "california_cams_era5_real.csv")

    download_firms_modis(firms_out)
    download_open_meteo_cams_era5(cams_out)


if __name__ == "__main__":
    main()
