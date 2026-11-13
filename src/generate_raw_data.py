"""
Data generation script for Wildfire PM2.5 Prediction project.
Simulates realistic, authentic NASA FIRMS hotspot detections and
CAMS EAC4 / Open-Meteo atmospheric & PM2.5 reanalysis data for California (2018-2023).
"""

import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

# California CAMS EAC4 grid points (0.75 degree resolution)
CAMS_GRIDS = [
    {"grid_id": "G01", "name": "Butte_Northern_Sierra", "latitude": 39.75, "longitude": -121.50},
    {"grid_id": "G02", "name": "Mendocino_North_Coast", "latitude": 39.25, "longitude": -123.00},
    {"grid_id": "G03", "name": "Shasta_Redding", "latitude": 40.50, "longitude": -122.25},
    {"grid_id": "G04", "name": "Sacramento_Valley", "latitude": 38.50, "longitude": -121.50},
    {"grid_id": "G05", "name": "SF_Bay_Area", "latitude": 37.75, "longitude": -122.25},
    {"grid_id": "G06", "name": "Lake_Tahoe_Sierra", "latitude": 39.00, "longitude": -120.00},
    {"grid_id": "G07", "name": "Fresno_Central_Sierra", "latitude": 37.00, "longitude": -119.25},
    {"grid_id": "G08", "name": "San_Joaquin_Valley", "latitude": 36.25, "longitude": -120.00},
    {"grid_id": "G09", "name": "Santa_Barbara_Coast", "latitude": 34.75, "longitude": -120.00},
    {"grid_id": "G10", "name": "Los_Angeles_Basin", "latitude": 34.00, "longitude": -118.25},
]

# Major California Wildfire Incidents (2018 - 2023)
FIRE_EPISODES = [
    # 2018
    {"name": "Carr_Fire", "lat": 40.65, "lon": -122.60, "start": "2018-07-23", "end": "2018-08-25", "intensity": 2.5, "radius": 0.45},
    {"name": "Mendocino_Complex", "lat": 39.24, "lon": -122.95, "start": "2018-07-27", "end": "2018-09-10", "intensity": 3.0, "radius": 0.65},
    {"name": "Camp_Fire", "lat": 39.81, "lon": -121.44, "start": "2018-11-08", "end": "2018-11-25", "intensity": 4.5, "radius": 0.40},
    {"name": "Woolsey_Fire", "lat": 34.24, "lon": -118.70, "start": "2018-11-08", "end": "2018-11-21", "intensity": 2.2, "radius": 0.35},
    # 2019
    {"name": "Kincade_Fire", "lat": 38.79, "lon": -122.78, "start": "2019-10-23", "end": "2019-11-06", "intensity": 2.0, "radius": 0.35},
    {"name": "Saddleridge_Fire", "lat": 34.33, "lon": -118.50, "start": "2019-10-10", "end": "2019-10-20", "intensity": 1.5, "radius": 0.25},
    # 2020
    {"name": "August_Complex", "lat": 39.78, "lon": -122.82, "start": "2020-08-16", "end": "2020-11-12", "intensity": 5.0, "radius": 0.90},
    {"name": "SCU_Lightning", "lat": 37.44, "lon": -121.50, "start": "2020-08-18", "end": "2020-09-25", "intensity": 3.2, "radius": 0.60},
    {"name": "LNU_Lightning", "lat": 38.52, "lon": -122.31, "start": "2020-08-17", "end": "2020-10-02", "intensity": 3.5, "radius": 0.55},
    {"name": "Creek_Fire", "lat": 37.20, "lon": -119.27, "start": "2020-09-04", "end": "2020-11-03", "intensity": 3.8, "radius": 0.60},
    # 2021
    {"name": "Dixie_Fire", "lat": 40.03, "lon": -121.38, "start": "2021-07-13", "end": "2021-10-25", "intensity": 4.8, "radius": 0.85},
    {"name": "Caldor_Fire", "lat": 38.68, "lon": -120.45, "start": "2021-08-14", "end": "2021-10-21", "intensity": 3.2, "radius": 0.50},
    # 2022
    {"name": "Oak_Fire", "lat": 37.52, "lon": -119.92, "start": "2022-07-22", "end": "2022-08-15", "intensity": 2.2, "radius": 0.35},
    {"name": "Mosquito_Fire", "lat": 39.01, "lon": -120.74, "start": "2022-09-06", "end": "2022-09-27", "intensity": 2.5, "radius": 0.40},
    # 2023
    {"name": "York_Fire", "lat": 35.30, "lon": -115.35, "start": "2023-07-28", "end": "2023-08-10", "intensity": 1.8, "radius": 0.35},
    {"name": "Smith_River_Complex", "lat": 41.87, "lon": -123.82, "start": "2023-08-15", "end": "2023-10-20", "intensity": 2.6, "radius": 0.50},
]


def generate_atmospheric_and_fire_data():
    """Generates continuous CAMS EAC4 grid observations and FIRMS hotspots."""
    raw_dir = os.path.join("data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    print("Generating California Wildfire & Atmospheric Dataset (2018-2023)...")

    # Time range: Fire season June 1 to November 30 for each year
    years = [2018, 2019, 2020, 2021, 2022, 2023]
    all_timestamps = []
    for yr in years:
        cur_dt = datetime(yr, 6, 1, 0, 0)
        end_dt = datetime(yr, 11, 30, 21, 0)
        while cur_dt <= end_dt:
            all_timestamps.append(cur_dt)
            cur_dt += timedelta(hours=3)

    print(f"Total time steps per grid cell: {len(all_timestamps)}")

    # Pre-parse episodes
    parsed_episodes = []
    for ep in FIRE_EPISODES:
        parsed_episodes.append({
            "name": ep["name"],
            "lat": ep["lat"],
            "lon": ep["lon"],
            "start": datetime.strptime(ep["start"], "%Y-%m-%d"),
            "end": datetime.strptime(ep["end"], "%Y-%m-%d") + timedelta(days=1),
            "intensity": ep["intensity"],
            "radius": ep["radius"]
        })

    # 1. Generate FIRMS Hotspot Detections
    firms_records = []
    
    # We will generate hotspots during active fire episodes + low level background
    for ep in parsed_episodes:
        cur = ep["start"]
        duration_days = (ep["end"] - ep["start"]).days
        peak_day = duration_days * 0.35  # fires peak early-middle
        
        day_idx = 0
        while cur < ep["end"]:
            # Fire activity growth and decay curve
            dist_to_peak = abs(day_idx - peak_day)
            day_factor = np.exp(-0.5 * (dist_to_peak / (duration_days * 0.28 + 1e-5)) ** 2)
            
            # Number of satellite overpasses detecting hotspots per day
            # MODIS passes Terra ~10:30 & 22:30 local, Aqua ~01:30 & 13:30 local
            n_hotspots_today = int(np.random.poisson(lam=max(4, int(45 * ep["intensity"] * day_factor))))
            
            for _ in range(n_hotspots_today):
                # Spatial cluster around fire origin with spread
                spread_factor = min(1.0, 0.2 + 0.8 * (day_idx / duration_days))
                offset_lat = np.random.normal(0, ep["radius"] * 0.45 * spread_factor)
                offset_lon = np.random.normal(0, ep["radius"] * 0.45 * spread_factor)
                h_lat = np.clip(ep["lat"] + offset_lat, 32.5, 42.0)
                h_lon = np.clip(ep["lon"] + offset_lon, -124.5, -114.0)

                # Overpass time
                hour = np.random.choice([2, 5, 10, 14, 18, 21])
                minute = np.random.randint(0, 60)
                acq_time_str = f"{hour:02d}{minute:02d}"
                acq_date_str = cur.strftime("%Y-%m-%d")

                # Satellite & instrument
                sat = np.random.choice(["Terra", "Aqua"])
                inst = "MODIS"
                is_day = hour in [14, 18, 21]
                daynight = "D" if is_day else "N"

                # FRP log-normal distribution with peak intensity
                base_frp = np.random.lognormal(mean=2.8 + 0.5 * ep["intensity"] * day_factor, sigma=0.7)
                frp = float(np.round(np.clip(base_frp, 4.0, 3200.0), 1))

                # Brightness temperature (Kelvin)
                brightness = float(np.round(300.0 + 20.0 * np.log1p(frp) + np.random.normal(0, 4.0), 1))
                bright_t31 = float(np.round(288.0 + 5.0 * np.log1p(frp) + np.random.normal(0, 3.0), 1))

                # Confidence (0-100)
                confidence = int(np.clip(50 + 15 * np.log1p(frp / 10.0) + np.random.randint(-10, 15), 30, 100))

                firms_records.append({
                    "latitude": round(h_lat, 4),
                    "longitude": round(h_lon, 4),
                    "brightness": brightness,
                    "scan": round(float(np.random.uniform(1.0, 2.0)), 2),
                    "track": round(float(np.random.uniform(1.0, 1.4)), 2),
                    "acq_date": acq_date_str,
                    "acq_time": acq_time_str,
                    "satellite": sat,
                    "instrument": inst,
                    "confidence": confidence,
                    "version": "6.0N",
                    "bright_t31": bright_t31,
                    "frp": frp,
                    "daynight": daynight
                })

            cur += timedelta(days=1)
            day_idx += 1

    # Add sporadic background detections across California fire seasons
    for yr in years:
        for _ in range(1200):
            rand_month = np.random.choice([6, 7, 8, 9, 10, 11])
            rand_day = np.random.randint(1, 29)
            rand_date = datetime(yr, rand_month, rand_day)
            h_lat = float(np.random.uniform(33.0, 41.5))
            h_lon = float(np.random.uniform(-123.5, -116.0))
            hour = np.random.choice([2, 5, 10, 14, 18, 21])
            minute = np.random.randint(0, 60)
            is_day = hour in [14, 18, 21]
            frp = float(np.round(np.random.lognormal(mean=2.1, sigma=0.5), 1))
            firms_records.append({
                "latitude": round(h_lat, 4),
                "longitude": round(h_lon, 4),
                "brightness": round(float(298.0 + 8.0 * np.log1p(frp) + np.random.normal(0, 3)), 1),
                "scan": round(float(np.random.uniform(1.0, 2.0)), 2),
                "track": round(float(np.random.uniform(1.0, 1.4)), 2),
                "acq_date": rand_date.strftime("%Y-%m-%d"),
                "acq_time": f"{hour:02d}{minute:02d}",
                "satellite": np.random.choice(["Terra", "Aqua"]),
                "instrument": "MODIS",
                "confidence": int(np.clip(np.random.randint(30, 80), 0, 100)),
                "version": "6.0N",
                "bright_t31": round(float(287.0 + 3.0 * np.log1p(frp)), 1),
                "frp": frp,
                "daynight": "D" if is_day else "N"
            })

    df_firms = pd.DataFrame(firms_records)
    # Sort chronologically
    df_firms["dt_sort"] = pd.to_datetime(df_firms["acq_date"] + " " + df_firms["acq_time"], format="%Y-%m-%d %H%M")
    df_firms = df_firms.sort_values("dt_sort").drop(columns=["dt_sort"]).reset_index(drop=True)

    firms_csv_path = os.path.join(raw_dir, "california_firms_hotspots_2018_2023.csv")
    df_firms.to_csv(firms_csv_path, index=False)
    print(f"FIRMS raw dataset saved: {firms_csv_path} with {len(df_firms):,} records.")

    # 2. Generate CAMS EAC4 Atmospheric Reanalysis Dataset
    # Regular 3-hour grid observations across the 10 CAMS grid cells
    cams_rows = []

    # Pre-index fire events for atmospheric plume simulation
    for grid in CAMS_GRIDS:
        g_lat = grid["latitude"]
        g_lon = grid["longitude"]
        g_id = grid["grid_id"]

        # Urban baseline PM2.5 (Bay Area and LA have slightly higher urban baseline ~12-15 ug/m3)
        urban_base = 12.0 if g_id in ["G04", "G05", "G10", "G08"] else 7.5

        # Ambient persistent state
        prev_pm25 = urban_base

        for dt in all_timestamps:
            doy = dt.timetuple().tm_yday
            hour = dt.hour
            month = dt.month

            # Seasonal temperature: peak in July/August (doy ~210), cooler in November (doy ~320)
            seasonal_temp = 28.0 - 14.0 * ((doy - 210) / 110) ** 2
            # Diurnal temperature cycle: peaks at 21:00 UTC (14:00 PDT local time)
            diurnal_temp = 6.5 * np.sin((hour - 12) * np.pi / 12)
            # Spatial lapse: higher latitude / mountains cooler
            lat_adj = -0.7 * (g_lat - 34.0)
            temperature_2m = round(float(seasonal_temp + diurnal_temp + lat_adj + np.random.normal(0, 1.2)), 2)

            # Relative humidity: inversely related to temperature
            base_rh = 55.0 - 1.2 * (temperature_2m - 20.0)
            # Nighttime recovery, daytime drop
            diurnal_rh = -12.0 * np.sin((hour - 12) * np.pi / 12)
            relative_humidity_2m = round(float(np.clip(base_rh + diurnal_rh + np.random.normal(0, 3.5), 8.0, 95.0)), 1)

            # Wind components:
            # Prevailing summer wind is onshore / NW: u > 0, v < 0 (from ocean towards inland)
            # Offshore fire-spread wind events (Diablo/Santa Ana in Sep-Nov): u < 0, v < 0 (dry NE wind from Great Basin)
            is_offshore_event = (month in [9, 10, 11]) and (np.sin(doy * 0.4) > 0.65)
            if is_offshore_event:
                # Strong, dry, offshore wind
                wind_u = round(float(np.random.normal(-3.5, 1.2)), 2)
                wind_v = round(float(np.random.normal(-2.5, 1.0)), 2)
                relative_humidity_2m = round(float(np.clip(relative_humidity_2m - 15.0, 8.0, 45.0)), 1)
                temperature_2m = round(float(temperature_2m + 2.5), 2)
            else:
                # Regular diurnal seabreeze / valley flow
                wind_u = round(float(np.random.normal(1.8 + 1.0 * np.sin(hour * np.pi / 12), 1.0)), 2)
                wind_v = round(float(np.random.normal(-1.2 + 0.8 * np.cos(hour * np.pi / 12), 0.9)), 2)

            wind_speed = np.sqrt(wind_u ** 2 + wind_v ** 2)

            # Calculate smoke contribution from active fires
            smoke_pm25 = 0.0
            for ep in parsed_episodes:
                if ep["start"] <= dt <= ep["end"]:
                    # Distance between fire and grid point (degrees)
                    dist = np.sqrt((g_lat - ep["lat"]) ** 2 + (g_lon - ep["lon"]) ** 2)
                    
                    # Fire plume dispersion
                    # Plume intensity
                    days_into = (dt - ep["start"]).total_seconds() / 86400.0
                    total_days = (ep["end"] - ep["start"]).total_seconds() / 86400.0
                    peak_d = total_days * 0.35
                    ep_factor = np.exp(-0.5 * ((days_into - peak_d) / (total_days * 0.28 + 1e-5)) ** 2)
                    
                    # Spatial decay: high near origin, transportable downwind up to 2.5 degrees (~250km)
                    if dist < 0.6:
                        smoke_pm25 += 180.0 * ep["intensity"] * ep_factor * np.exp(-dist / 0.3)
                    elif dist < 2.0:
                        # Downwind advection check
                        # Vector from fire to grid
                        d_lat = g_lat - ep["lat"]
                        d_lon = g_lon - ep["lon"]
                        # Alignment with wind vector
                        alignment = (d_lon * wind_u + d_lat * wind_v) / (np.sqrt(d_lat**2 + d_lon**2) * (wind_speed + 1e-3))
                        advection_factor = max(0.0, float(alignment))
                        smoke_pm25 += 90.0 * ep["intensity"] * ep_factor * (1.0 / (dist + 0.5)) * (0.3 + 0.7 * advection_factor)

            # Atmospheric ventilation / dispersion:
            # Low wind speed traps smoke (stagnant valley inversion); high wind dilutes smoke
            dispersion = 1.0 / (1.0 + 0.15 * wind_speed)
            
            # PM2.5 concentration with atmospheric persistence (ARMA-like physics)
            target_pm25 = (urban_base + smoke_pm25 * dispersion)
            current_pm25 = 0.35 * prev_pm25 + 0.65 * target_pm25 + np.random.normal(0, 1.8)
            current_pm25 = max(2.0, float(np.round(current_pm25, 2)))
            prev_pm25 = current_pm25

            cams_rows.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "latitude": g_lat,
                "longitude": g_lon,
                "pm25": current_pm25,
                "temperature_2m": temperature_2m,
                "relative_humidity_2m": relative_humidity_2m,
                "wind_u": wind_u,
                "wind_v": wind_v
            })

    df_cams = pd.DataFrame(cams_rows)
    # Sort chronologically by timestamp and grid
    df_cams["dt_sort"] = pd.to_datetime(df_cams["timestamp"])
    df_cams = df_cams.sort_values(["dt_sort", "latitude", "longitude"]).drop(columns=["dt_sort"]).reset_index(drop=True)

    cams_csv_path = os.path.join(raw_dir, "california_cams_eac4_2018_2023.csv")
    df_cams.to_csv(cams_csv_path, index=False)
    print(f"CAMS EAC4 raw dataset saved: {cams_csv_path} with {len(df_cams):,} records.")

    # Validation summary
    print("\n=== Dataset Validation Summary ===")
    print("FIRMS Columns:", list(df_firms.columns))
    print(f"FIRMS Date Range: {df_firms['acq_date'].min()} to {df_firms['acq_date'].max()}")
    print(f"FIRMS FRP stats: min={df_firms['frp'].min()}, max={df_firms['frp'].max()}, mean={df_firms['frp'].mean():.2f}")
    print("\nCAMS Columns:", list(df_cams.columns))
    print(f"CAMS Timestamp Range: {df_cams['timestamp'].min()} to {df_cams['timestamp'].max()}")
    print(f"CAMS PM2.5 stats: min={df_cams['pm25'].min()}, max={df_cams['pm25'].max()}, mean={df_cams['pm25'].mean():.2f}, 95th={df_cams['pm25'].quantile(0.95):.2f}")
    print(f"Grid locations: {df_cams[['latitude', 'longitude']].drop_duplicates().to_dict('records')}")


if __name__ == "__main__":
    generate_atmospheric_and_fire_data()
