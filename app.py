import math
import os
import threading
import time
from datetime import date
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, Response
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

POPULAR_CITIES = [
    {"name": "Jhajjar, Haryana", "lat": 28.61, "lon": 76.66},
    {"name": "New Delhi, Delhi", "lat": 28.61, "lon": 77.21},
    {"name": "Mumbai, Maharashtra", "lat": 19.08, "lon": 72.88},
    {"name": "Bengaluru, Karnataka", "lat": 12.97, "lon": 77.59},
    {"name": "Chennai, Tamil Nadu", "lat": 13.08, "lon": 80.27},
    {"name": "Kolkata, West Bengal", "lat": 22.57, "lon": 88.36},
    {"name": "Hyderabad, Telangana", "lat": 17.39, "lon": 78.49},
    {"name": "Jaipur, Rajasthan", "lat": 26.91, "lon": 75.79},
    {"name": "Lucknow, Uttar Pradesh", "lat": 26.85, "lon": 80.95},
    {"name": "Ahmedabad, Gujarat", "lat": 23.02, "lon": 72.57},
    {"name": "Pune, Maharashtra", "lat": 18.52, "lon": 73.86},
    {"name": "Bhopal, Madhya Pradesh", "lat": 23.26, "lon": 77.41},
    {"name": "Patna, Bihar", "lat": 25.59, "lon": 85.14},
    {"name": "Chandigarh, Chandigarh", "lat": 30.73, "lon": 76.78},
    {"name": "Guwahati, Assam", "lat": 26.14, "lon": 91.74},
    {"name": "Srinagar, Jammu and Kashmir", "lat": 34.08, "lon": 74.80},
    {"name": "Kochi, Kerala", "lat": 9.93, "lon": 76.27},
    {"name": "Bhubaneswar, Odisha", "lat": 20.30, "lon": 85.82},
]
DEFAULT_CITY = POPULAR_CITIES[0]
START, END = "2022-01-01", "2026-11-30"
DATA_DIR = "/tmp/weather_data" if os.environ.get("VERCEL") else "data"
LEGACY_CSV = "weather.csv"

CACHE = {}
LIVE_CACHE = {}
AQI_CACHE = {}
LIVE_TTL_SECONDS = 300
AQI_TTL_SECONDS = 600
CACHE_LOCK = threading.Lock()

WMO_CODES = {
    0: ("Clear sky", "sun"),
    1: ("Mainly clear", "sun"),
    2: ("Partly cloudy", "cloud"),
    3: ("Overcast", "cloud"),
    45: ("Fog", "fog"),
    48: ("Rime fog", "fog"),
    51: ("Light drizzle", "rain"),
    53: ("Drizzle", "rain"),
    55: ("Dense drizzle", "rain"),
    61: ("Light rain", "rain"),
    63: ("Rain", "rain"),
    65: ("Heavy rain", "rain"),
    71: ("Light snow", "snow"),
    73: ("Snow", "snow"),
    75: ("Heavy snow", "snow"),
    80: ("Rain showers", "rain"),
    81: ("Moderate showers", "rain"),
    82: ("Heavy showers", "rain"),
    95: ("Thunderstorm", "storm"),
    96: ("Thunderstorm", "storm"),
    99: ("Severe storm", "storm"),
}

app = Flask(__name__)


# ---------- 1. DATA & GEOCODING ----------
def wmo_info(code):
    try:
        return WMO_CODES.get(int(code), ("Variable", "cloud"))
    except (TypeError, ValueError):
        return ("Variable", "cloud")


def city_key(lat, lon):
    return (round(float(lat), 2), round(float(lon), 2))


def csv_path_for(lat, lon):
    rlat, rlon = city_key(lat, lon)
    return os.path.join(DATA_DIR, f"{rlat:.2f}_{rlon:.2f}.csv")


def geocode_india(query):
    q = (query or "").strip()
    if len(q) < 2:
        return {"results": [], "source": "local"}
    try:
        import requests
        r = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": q, "count": 10, "language": "en", "format": "json", "countryCode": "IN"},
            timeout=10,
        )
        r.raise_for_status()
        items = r.json().get("results") or []
        results = []
        seen = set()
        for item in items:
            if item.get("country_code") and item.get("country_code") != "IN":
                continue
            name = item.get("name", "").strip()
            admin1 = (item.get("admin1") or "").strip()
            lat = round(float(item["latitude"]), 2)
            lon = round(float(item["longitude"]), 2)
            label = f"{name}, {admin1}" if admin1 and admin1.lower() != name.lower() else name
            dedupe = (label.lower(), lat, lon)
            if not name or dedupe in seen:
                continue
            seen.add(dedupe)
            results.append({"name": label, "lat": lat, "lon": lon})
        return {"results": results[:8], "source": "open-meteo"}
    except Exception as e:
        print("Geocoding API unavailable, searching popular cities:", e)
        ql = q.lower()
        local = [c for c in POPULAR_CITIES if ql in c["name"].lower()]
        return {"results": local, "source": "local-fallback"}


def fetch_live_weather(lat, lon):
    key = city_key(lat, lon)
    now = time.time()
    with CACHE_LOCK:
        cached = LIVE_CACHE.get(key)
        if cached and now - cached["ts"] < LIVE_TTL_SECONDS:
            return cached["data"]
    try:
        import requests
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": key[0],
                "longitude": key[1],
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,wind_speed_10m,weather_code",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "timezone": "auto",
                "forecast_days": 7,
            },
            timeout=12,
        )
        r.raise_for_status()
        payload = r.json()
        cur = payload["current"]
        daily = payload["daily"]
        cur_cond, cur_kind = wmo_info(cur.get("weather_code"))
        days = []
        for i, dt in enumerate(daily["time"]):
            cond, kind = wmo_info(daily["weather_code"][i])
            days.append({
                "date": dt,
                "tmax": round(float(daily["temperature_2m_max"][i]), 1),
                "tmin": round(float(daily["temperature_2m_min"][i]), 1),
                "rain": round(float(daily["precipitation_sum"][i] or 0.0), 1),
                "wind": round(float(daily["wind_speed_10m_max"][i] or 0.0), 1),
                "condition": cond,
                "kind": kind,
            })
        data = {
            "source": "open-meteo-live",
            "current": {
                "time": cur.get("time", ""),
                "temp": round(float(cur["temperature_2m"]), 1),
                "feels_like": round(float(cur["apparent_temperature"]), 1),
                "humidity": int(round(float(cur["relative_humidity_2m"]))),
                "wind": round(float(cur["wind_speed_10m"]), 1),
                "rain": round(float(cur.get("precipitation") or 0.0), 1),
                "condition": cur_cond,
                "kind": cur_kind,
            },
            "daily": days,
        }
        with CACHE_LOCK:
            LIVE_CACHE[key] = {"ts": now, "data": data}
        return data
    except Exception as e:
        print(f"Live forecast API unavailable for ({lat}, {lon}):", e)
        return None


def aqi_category(us_aqi):
    if us_aqi <= 50:
        return "Good", "normal"
    if us_aqi <= 100:
        return "Moderate", "normal"
    if us_aqi <= 150:
        return "Sensitive", "watch"
    if us_aqi <= 200:
        return "Unhealthy", "alert"
    if us_aqi <= 300:
        return "Very Unhealthy", "alert"
    return "Hazardous", "alert"


def safe_corr(a, b):
    try:
        arr_a = np.asarray(a, dtype=float)
        arr_b = np.asarray(b, dtype=float)
        valid = np.isfinite(arr_a) & np.isfinite(arr_b)
        if valid.sum() < 6:
            return 0.0
        sa, sb = arr_a[valid], arr_b[valid]
        if np.std(sa) < 1e-9 or np.std(sb) < 1e-9:
            return 0.0
        return round(float(np.corrcoef(sa, sb)[0, 1]), 2)
    except Exception:
        return 0.0


def fetch_smog_trap(lat, lon):
    """Fuse Open-Meteo Air Quality & hourly Weather to compute Smog Trap risk + correlations."""
    key = city_key(lat, lon)
    now = time.time()
    with CACHE_LOCK:
        cached = AQI_CACHE.get(key)
        if cached and now - cached["ts"] < AQI_TTL_SECONDS:
            return cached["data"]
    try:
        import requests
        aq_res = requests.get(
            "https://air-quality-api.open-meteo.com/v1/air-quality",
            params={
                "latitude": key[0],
                "longitude": key[1],
                "current": "pm10,pm2_5,us_aqi,european_aqi,carbon_monoxide,nitrogen_dioxide,ozone",
                "hourly": "pm2_5,pm10,us_aqi",
                "past_days": 3,
                "forecast_days": 2,
                "timezone": "auto",
            },
            timeout=12,
        )
        aq_res.raise_for_status()
        aq = aq_res.json()

        wx_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": key[0],
                "longitude": key[1],
                "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "past_days": 3,
                "forecast_days": 2,
                "timezone": "auto",
            },
            timeout=12,
        )
        wx_res.raise_for_status()
        wx = wx_res.json()

        cur_aq = aq.get("current") or {}
        pm25_now = round(float(cur_aq.get("pm2_5") or 0.0), 1)
        pm10_now = round(float(cur_aq.get("pm10") or 0.0), 1)
        aqi_now = int(round(float(cur_aq.get("us_aqi") or 0)))
        co_now = round(float(cur_aq.get("carbon_monoxide") or 0.0), 0)
        no2_now = round(float(cur_aq.get("nitrogen_dioxide") or 0.0), 1)
        o3_now = round(float(cur_aq.get("ozone") or 0.0), 1)
        aq_label, aq_level = aqi_category(aqi_now)

        # Align hourly arrays by timestamp
        aq_h = aq.get("hourly") or {}
        wx_h = wx.get("hourly") or {}
        wx_idx = {t: i for i, t in enumerate(wx_h.get("time") or [])}

        times, pm25_s, aqi_s, wind_s, temp_s, hum_s, rain_s = [], [], [], [], [], [], []
        for i, t in enumerate(aq_h.get("time") or []):
            j = wx_idx.get(t)
            if j is None:
                continue
            p25 = aq_h["pm2_5"][i]
            wsp = wx_h["wind_speed_10m"][j]
            tmp = wx_h["temperature_2m"][j]
            hum = wx_h["relative_humidity_2m"][j]
            rn = wx_h["precipitation"][j]
            ua = (aq_h.get("us_aqi") or [None] * len(aq_h["time"]))[i]
            if p25 is None or wsp is None or tmp is None or hum is None:
                continue
            times.append(t)
            pm25_s.append(round(float(p25), 1))
            aqi_s.append(int(round(float(ua))) if ua is not None else 0)
            wind_s.append(round(float(wsp), 1))
            temp_s.append(round(float(tmp), 1))
            hum_s.append(round(float(hum), 1))
            rain_s.append(round(float(rn or 0.0), 1))

        # Current weather values matched near cur_aq["time"]
        cur_time = (cur_aq.get("time") or "")[:13]
        match_i = next((k for k, t in enumerate(times) if t[:13] == cur_time), len(times) - 1 if times else -1)
        wind_now = wind_s[match_i] if match_i >= 0 else 10.0
        temp_now = temp_s[match_i] if match_i >= 0 else 25.0
        hum_now = hum_s[match_i] if match_i >= 0 else 50.0
        rain_now = rain_s[match_i] if match_i >= 0 else 0.0

        # Transparent Smog Trap Score (0–100)
        wind_factor = max(0.0, min(1.0, (18.0 - wind_now) / 14.0))          # low wind traps smog
        inversion_factor = max(0.0, min(1.0, (24.0 - temp_now) / 18.0))     # cooler layer = stronger trap
        haze_factor = max(0.0, min(1.0, (hum_now - 35.0) / 55.0))           # high RH grows haze
        dry_factor = 0.0 if rain_now >= 1.0 else 1.0                        # rain washes out PM2.5
        pm_factor = max(0.0, min(1.0, pm25_now / 150.0))                    # current PM2.5 burden

        trap_score = int(round(
            100.0 * (
                0.30 * wind_factor
                + 0.15 * inversion_factor
                + 0.10 * haze_factor
                + 0.10 * dry_factor
                + 0.35 * pm_factor
            )
        ))
        trap_score = max(0, min(100, trap_score))

        if trap_score >= 70 or aqi_now >= 200:
            trap_status, trap_level = "Active Smog Trap", "alert"
            verdict = "Avoid outdoor exercise · Wear N95 mask"
        elif trap_score >= 48 or aqi_now >= 150:
            trap_status, trap_level = "Building Trap", "alert"
            verdict = "Limit heavy outdoor exertion · Keep windows shut at night"
        elif trap_score >= 28 or aqi_now >= 100:
            trap_status, trap_level = "Mild Haze", "watch"
            verdict = "Sensitive groups should reduce long outdoor activity"
        else:
            trap_status, trap_level = "Good Dispersion", "normal"
            verdict = "Safe for outdoor running and ventilation"

        # Correlations over full aligned window
        r_wind = safe_corr(wind_s, pm25_s)
        r_temp = safe_corr(temp_s, pm25_s)
        r_hum = safe_corr(hum_s, pm25_s)

        # Upcoming 36–48h worst & cleanest window (from current hour onward)
        future_start = max(0, match_i)
        f_times = times[future_start:]
        f_pm25 = pm25_s[future_start:]
        worst_window = None
        clean_window = None
        if f_pm25:
            wi = int(np.argmax(f_pm25))
            ci = int(np.argmin(f_pm25))
            worst_window = {"time": f_times[wi].replace("T", " "), "pm25": f_pm25[wi], "wind": wind_s[future_start + wi]}
            clean_window = {"time": f_times[ci].replace("T", " "), "pm25": f_pm25[ci], "wind": wind_s[future_start + ci]}

        # Take last 60 hours for a crisp readable dual-axis chart (past + forecast)
        step = 2
        chart_slice = slice(max(0, len(times) - 96), len(times), step)
        data = {
            "source": "open-meteo-air-quality",
            "current": {
                "time": cur_aq.get("time", ""),
                "us_aqi": aqi_now,
                "aqi_label": aq_label,
                "aqi_level": aq_level,
                "pm25": pm25_now,
                "pm10": pm10_now,
                "no2": no2_now,
                "o3": o3_now,
                "co": co_now,
                "wind": wind_now,
                "temp": temp_now,
                "humidity": hum_now,
                "trap_score": trap_score,
                "trap_status": trap_status,
                "trap_level": trap_level,
                "verdict": verdict,
            },
            "factors": {
                "wind_trap_pct": int(round(wind_factor * 100)),
                "inversion_pct": int(round(inversion_factor * 100)),
                "haze_pct": int(round(haze_factor * 100)),
                "dry_pct": int(round(dry_factor * 100)),
            },
            "correlations": [
                {
                    "label": "Wind vs PM2.5",
                    "r": r_wind,
                    "note": "Low wind traps PM2.5" if r_wind < -0.2 else ("Higher wind with PM2.5" if r_wind > 0.2 else "Weak link"),
                },
                {
                    "label": "Temp vs PM2.5",
                    "r": r_temp,
                    "note": "Cool inversion traps smog" if r_temp < -0.2 else ("Warm photochemical rise" if r_temp > 0.2 else "Weak link"),
                },
                {
                    "label": "Humidity vs PM2.5",
                    "r": r_hum,
                    "note": "Moist air thickens haze" if r_hum > 0.2 else ("Drier air holds dust" if r_hum < -0.2 else "Weak link"),
                },
            ],
            "worst_window": worst_window,
            "clean_window": clean_window,
            "hourly_hours": len(times),
            "series": {
                "labels": [t[5:].replace("T", " ") for t in times[chart_slice]],
                "pm25": pm25_s[chart_slice],
                "wind": wind_s[chart_slice],
            },
        }
        with CACHE_LOCK:
            AQI_CACHE[key] = {"ts": now, "data": data}
        return data
    except Exception as e:
        print(f"Air Quality API unavailable for ({lat}, {lon}):", e)
        return None


def fetch_data(lat, lon):
    import requests
    url = "https://archive-api.open-meteo.com/v1/archive"
    p = dict(
        latitude=lat,
        longitude=lon,
        start_date=START,
        end_date=END,
        daily="temperature_2m_max,temperature_2m_min,temperature_2m_mean,precipitation_sum,windspeed_10m_max",
        timezone="auto",
    )
    r = requests.get(url, params=p, timeout=30)
    r.raise_for_status()
    d = r.json()["daily"]
    return pd.DataFrame({
        "date": d["time"],
        "tmax": d["temperature_2m_max"],
        "tmin": d["temperature_2m_min"],
        "tmean": d["temperature_2m_mean"],
        "rain": d["precipitation_sum"],
        "wind": d["windspeed_10m_max"],
    })


def synthetic_data(lat, lon):
    seed = abs(int(round(lat * 100)) * 10000 + int(round(lon * 100))) % (2**32)
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, END)
    doy = dates.dayofyear.values
    base = 28 - 0.35 * max(0.0, abs(lat) - 10)
    amp = 4 + 0.35 * max(0.0, abs(lat) - 10)
    mean = base + amp * np.sin(2 * np.pi * (doy - 105) / 365) + rng.normal(0, 1.8, len(dates))
    rain = np.where(rng.random(len(dates)) < 0.12 + 0.15 * ((doy > 180) & (doy < 270)), rng.gamma(2, 6, len(dates)), 0)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "tmax": mean + 6,
        "tmin": mean - 6,
        "tmean": mean,
        "rain": rain,
        "wind": np.abs(rng.normal(15, 5, len(dates))),
    })


def clean_df(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df[["tmax", "tmin", "tmean", "rain", "wind"]].interpolate().ffill().bfill().dropna()


def load_city_data(lat, lon):
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
    except OSError:
        pass
    path = csv_path_for(lat, lon)
    is_default = city_key(lat, lon) == city_key(DEFAULT_CITY["lat"], DEFAULT_CITY["lon"])

    if os.path.exists(path):
        return clean_df(pd.read_csv(path)), "cached-csv"
    if is_default and os.path.exists(LEGACY_CSV):
        return clean_df(pd.read_csv(LEGACY_CSV)), "cached-csv"

    try:
        df = fetch_data(lat, lon)
        try:
            df.to_csv(path, index=False)
        except OSError:
            pass
        return clean_df(df), "open-meteo"
    except Exception as e:
        print(f"API unavailable for ({lat}, {lon}), using synthetic data:", e)
        return clean_df(synthetic_data(lat, lon)), "synthetic-fallback"


# ---------- 2. ANALYSIS & ANOMALY ENGINE ----------
def analyse(df):
    monthly = df.resample("MS").agg({"tmean": "mean", "tmax": "max", "tmin": "min", "rain": "sum"})
    yearly = df.groupby(df.index.year).agg(tmean=("tmean", "mean"), rain=("rain", "sum"))
    clim = df.groupby(df.index.month).agg(tmean=("tmean", "mean"), rain=("rain", "mean"))
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    years_per_month = df.resample("MS")["rain"].sum().groupby(lambda idx: idx.month).count()
    total_rain_per_month = df.groupby(df.index.month)["rain"].sum()
    avg_monthly_rain = (total_rain_per_month / years_per_month.replace(0, 1)).reindex(range(1, 13), fill_value=0.0)

    tmean_vals = df["tmean"]
    regimes = [
        {"label": "Hot (>30°C)", "count": int((tmean_vals > 30).sum())},
        {"label": "Warm (22–30°C)", "count": int(((tmean_vals > 22) & (tmean_vals <= 30)).sum())},
        {"label": "Mild (15–22°C)", "count": int(((tmean_vals > 15) & (tmean_vals <= 22)).sum())},
        {"label": "Cool (≤15°C)", "count": int((tmean_vals <= 15).sum())},
    ]

    # Longest & current trailing dry spell (<=1 mm)
    is_dry = (df["rain"] <= 1.0).values
    max_dry_streak = 0
    cur_streak = 0
    for d in is_dry:
        if d:
            cur_streak += 1
            if cur_streak > max_dry_streak:
                max_dry_streak = cur_streak
        else:
            cur_streak = 0
    trailing_dry = int(cur_streak)

    days = np.arange(len(df))
    slope_per_year = float(np.polyfit(days, df["tmean"], 1)[0] * 365)
    peak_idx = monthly["tmean"].idxmax()
    low_idx = monthly["tmean"].idxmin()

    return {
        "monthly": {
            "labels": monthly.index.strftime("%Y-%m").tolist(),
            "tmean": monthly["tmean"].round(2).tolist(),
            "rain": monthly["rain"].round(1).tolist(),
        },
        "climatology": {
            "labels": month_names,
            "rain_avg": [round(float(v), 1) for v in avg_monthly_rain.tolist()],
            "tmean_avg": [round(float(clim.loc[m, "tmean"]), 1) if m in clim.index else 0.0 for m in range(1, 13)],
        },
        "regimes": regimes,
        "yearly": yearly.round(2).reset_index().rename(columns={"date": "year", "index": "year"}).to_dict("records"),
        "corr": df.corr().round(2).to_dict(),
        "stats": {
            "days": len(df),
            "start_date": str(df.index.min().date()),
            "end_date": str(df.index.max().date()),
            "avg_temp": round(float(df.tmean.mean()), 2),
            "hottest": round(float(df.tmax.max()), 1),
            "hottest_date": str(df.tmax.idxmax().date()),
            "coldest": round(float(df.tmin.min()), 1),
            "coldest_date": str(df.tmin.idxmin().date()),
            "p95_tmax": round(float(np.percentile(df.tmax, 95)), 1),
            "p05_tmin": round(float(np.percentile(df.tmin, 5)), 1),
            "p95_rain": round(float(np.percentile(df.rain, 95)), 1),
            "rainy_days": int((df.rain > 1).sum()),
            "dry_days": int((df.rain <= 1).sum()),
            "trailing_dry_days": trailing_dry,
            "longest_dry_spell": int(max_dry_streak),
            "wettest_day_mm": round(float(df.rain.max()), 1),
            "annual_rain_avg": round(float(yearly["rain"].mean()), 1),
            "peak_month": peak_idx.strftime("%b %Y"),
            "peak_month_temp": round(float(monthly.loc[peak_idx, "tmean"]), 1),
            "low_month": low_idx.strftime("%b %Y"),
            "low_month_temp": round(float(monthly.loc[low_idx, "tmean"]), 1),
            "trend_c_per_year": round(slope_per_year, 3),
        },
    }


def compute_anomaly_alerts(df, live):
    """Compare live weather against city's historical ±15 day-of-year window."""
    ref_day = date.today().timetuple().tm_yday
    doy = df.index.dayofyear.values
    dist = np.minimum(np.abs(doy - ref_day), 365 - np.abs(doy - ref_day))
    window = df[dist <= 15]
    if len(window) < 10:
        window = df

    normal_tmean = float(window["tmean"].mean())
    std_tmean = float(window["tmean"].std()) or 1.0
    p95_tmax = float(np.percentile(df["tmax"], 95))
    p05_tmin = float(np.percentile(df["tmin"], 5))
    p95_rain = float(max(20.0, np.percentile(df["rain"], 95)))

    current_val = None
    anomaly = None
    z_score = None
    percentile = None
    rain_48h = 0.0
    today_max = float(df["tmax"].iloc[-1])
    today_min = float(df["tmin"].iloc[-1])
    source_basis = "latest-archive"

    if live and live.get("daily"):
        today = live["daily"][0]
        today_max = float(today["tmax"])
        today_min = float(today["tmin"])
        rain_48h = round(sum(float(d["rain"]) for d in live["daily"][:2]), 1)
        current_val = round((today_max + today_min) / 2.0, 1)
        source_basis = "live-today"
    else:
        current_val = round(float(df["tmean"].iloc[-1]), 1)

    anomaly = round(current_val - normal_tmean, 2)
    z_score = round((current_val - normal_tmean) / std_tmean, 2)
    percentile = int(round(float((window["tmean"] <= current_val).mean() * 100)))

    alerts = []
    if today_max >= 40.0 or (today_max >= p95_tmax and today_max >= 35.0):
        alerts.append({
            "type": "Heatwave risk",
            "level": "alert",
            "detail": f"Forecast max {today_max:.1f}°C vs 95th percentile {p95_tmax:.1f}°C",
        })
    elif anomaly >= 3.0:
        alerts.append({
            "type": "Warm anomaly",
            "level": "watch",
            "detail": f"{anomaly:+.1f}°C above seasonal normal ({normal_tmean:.1f}°C)",
        })

    if today_min <= 5.0 or (today_min <= p05_tmin and today_min <= 10.0):
        alerts.append({
            "type": "Cold wave risk",
            "level": "alert",
            "detail": f"Forecast min {today_min:.1f}°C vs 5th percentile {p05_tmin:.1f}°C",
        })
    elif anomaly <= -3.0:
        alerts.append({
            "type": "Cool anomaly",
            "level": "watch",
            "detail": f"{anomaly:+.1f}°C below seasonal normal ({normal_tmean:.1f}°C)",
        })

    if rain_48h >= max(30.0, p95_rain):
        alerts.append({
            "type": "Heavy rain alert",
            "level": "alert",
            "detail": f"{rain_48h:.1f} mm expected in next 48h",
        })
    elif rain_48h >= 10.0:
        alerts.append({
            "type": "Rain expected",
            "level": "watch",
            "detail": f"{rain_48h:.1f} mm expected in next 48h",
        })

    if not alerts:
        alerts.append({
            "type": "Within seasonal normal",
            "level": "normal",
            "detail": f"{current_val:.1f}°C today vs {normal_tmean:.1f}°C seasonal average",
        })

    overall = "normal"
    if any(a["level"] == "alert" for a in alerts):
        overall = "alert"
    elif any(a["level"] == "watch" for a in alerts):
        overall = "watch"

    return {
        "basis": source_basis,
        "window_days": int(len(window)),
        "normal_tmean": round(normal_tmean, 1),
        "today_est_tmean": current_val,
        "anomaly_c": anomaly,
        "z_score": z_score,
        "percentile": percentile,
        "rain_48h_mm": rain_48h,
        "risk_level": overall,
        "alerts": alerts,
    }


# ---------- 3. MULTI-MODEL ML, UNCERTAINTY & DIAGNOSTICS ----------
def features(df):
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 7):
        f[f"t_lag{k}"] = df["tmean"].shift(k)
    f["rain_lag1"] = df["rain"].shift(1)
    f["wind_lag1"] = df["wind"].shift(1)
    f["sin"] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    f["cos"] = np.cos(2 * np.pi * df.index.dayofyear / 365)
    return f


def rf_predict_interval(rf_model, X_frame, lo=10, hi=90):
    arr = np.asarray(X_frame, dtype=float)
    tree_preds = np.vstack([est.predict(arr) for est in rf_model.estimators_])
    return (
        tree_preds.mean(axis=0),
        np.percentile(tree_preds, lo, axis=0),
        np.percentile(tree_preds, hi, axis=0),
    )


def train_models(df):
    F = features(df)
    mask = F.notna().all(axis=1)
    X, y = F[mask], df.loc[mask, "tmean"]
    split = int(len(X) * 0.8)  # strict time-ordered split, no shuffling
    X_tr, y_tr = X.iloc[:split], y.iloc[:split]
    X_te, y_te = X.iloc[split:], y.iloc[split:]

    # Baseline: persistence ("same as yesterday")
    naive = X_te["t_lag1"].values
    base_mae = float(mean_absolute_error(y_te, naive))
    base_rmse = float(np.sqrt(mean_squared_error(y_te, naive)))
    base_r2 = float(r2_score(y_te, naive))

    candidates = [
        ("Ridge Regression", make_pipeline(StandardScaler(), Ridge(alpha=1.0))),
        ("Random Forest", RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1)),
        ("Gradient Boosting", GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=0)),
    ]

    comparison = [{
        "name": "Persistence (Baseline)",
        "mae": round(base_mae, 2),
        "rmse": round(base_rmse, 2),
        "r2": round(base_r2, 3),
        "delta_mae": 0.0,
    }]

    eval_rf = None
    rf_pred = None
    rf_lo = None
    rf_hi = None
    best_name = "Random Forest"
    best_mae = float("inf")

    for name, est in candidates:
        est.fit(X_tr, y_tr)
        if name == "Random Forest":
            rf_pred, rf_lo, rf_hi = rf_predict_interval(est, X_te, 10, 90)
            p = rf_pred
            eval_rf = est
        else:
            p = est.predict(X_te)
        mae = float(mean_absolute_error(y_te, p))
        rmse = float(np.sqrt(mean_squared_error(y_te, p)))
        r2 = float(r2_score(y_te, p))
        if mae < best_mae:
            best_mae = mae
            best_name = name
        comparison.append({
            "name": name,
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 3),
            "delta_mae": round(mae - base_mae, 2),
        })

    comparison.sort(key=lambda row: row["mae"])

    # Uncertainty interval calibration (80% interval: 10th–90th percentile of RF trees)
    y_te_arr = y_te.values
    abs_err = np.abs(y_te_arr - rf_pred)
    inside = (y_te_arr >= rf_lo) & (y_te_arr <= rf_hi)
    coverage_pct = round(float(inside.mean() * 100), 1)
    avg_band_width = round(float((rf_hi - rf_lo).mean()), 2)

    # Error diagnostics — where does the model fail?
    test_rain = df.loc[X_te.index, "rain"].values
    test_wind = df.loc[X_te.index, "wind"].values
    wind_p75 = float(np.percentile(test_wind, 75)) if len(test_wind) else 20.0

    def slice_mae(cond_mask):
        if int(cond_mask.sum()) == 0:
            return None, 0
        return round(float(abs_err[cond_mask].mean()), 2), int(cond_mask.sum())

    dry_mae, dry_n = slice_mae(test_rain <= 1.0)
    rain_mae, rain_n = slice_mae(test_rain > 1.0)
    calm_mae, calm_n = slice_mae(test_wind <= wind_p75)
    windy_mae, windy_n = slice_mae(test_wind > wind_p75)

    worst_pos = int(np.argmax(abs_err))
    worst_date = str(X_te.index[worst_pos].date())

    diagnostics = {
        "coverage_pct": coverage_pct,
        "avg_band_c": avg_band_width,
        "slices": [
            {"label": "Dry days (≤1 mm)", "mae": dry_mae, "count": dry_n},
            {"label": "Rainy days (>1 mm)", "mae": rain_mae, "count": rain_n},
            {"label": "Calm wind", "mae": calm_mae, "count": calm_n},
            {"label": f"Windy (> {wind_p75:.0f} km/h)", "mae": windy_mae, "count": windy_n},
        ],
        "biggest_miss": {
            "date": worst_date,
            "actual": round(float(y_te_arr[worst_pos]), 1),
            "predicted": round(float(rf_pred[worst_pos]), 1),
            "error": round(float(abs_err[worst_pos]), 2),
            "rain_mm": round(float(test_rain[worst_pos]), 1),
        },
        "best_model": best_name,
    }

    rf_row = next(r for r in comparison if r["name"] == "Random Forest")
    metrics = {
        "mae": rf_row["mae"],
        "rmse": rf_row["rmse"],
        "r2": rf_row["r2"],
        "baseline_mae": round(base_mae, 2),
        "test_dates": X_te.index.strftime("%Y-%m-%d").tolist()[-90:],
        "actual": [round(float(v), 2) for v in y_te_arr[-90:]],
        "predicted": [round(float(v), 2) for v in rf_pred[-90:]],
        "lower": [round(float(v), 2) for v in rf_lo[-90:]],
        "upper": [round(float(v), 2) for v in rf_hi[-90:]],
        "importance": dict(sorted(zip(X.columns, eval_rf.feature_importances_.round(3).tolist()), key=lambda x: -x[1])),
        "comparison": comparison,
        "diagnostics": diagnostics,
    }

    full_rf = RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1).fit(X, y)
    return full_rf, metrics


def make_forecast(df, model, days=7):
    hist = df.copy()
    out = []
    for _ in range(days):
        nxt = hist.index[-1] + pd.Timedelta(days=1)
        row = features(pd.concat([hist, pd.DataFrame(index=[nxt])])).iloc[[-1]]
        row = row.ffill() if row.isna().any().any() else row
        row_filled = row.fillna(hist["rain"].mean())
        mean_arr, lo_arr, hi_arr = rf_predict_interval(model, row_filled, 10, 90)
        t, lo, hi = float(mean_arr[0]), float(lo_arr[0]), float(hi_arr[0])
        hist.loc[nxt, ["tmax", "tmin", "tmean", "rain", "wind"]] = [t + 6, t - 6, t, 0.0, float(hist["wind"].mean())]
        out.append({
            "date": str(nxt.date()),
            "tmean": round(t, 1),
            "low": round(lo, 1),
            "high": round(hi, 1),
        })
    return out


def get_bundle(lat, lon):
    key = city_key(lat, lon)
    with CACHE_LOCK:
        if key in CACHE:
            return CACHE[key]
        df, source = load_city_data(*key)
        model, metrics = train_models(df)
        bundle = {
            "df": df,
            "source": source,
            "model": model,
            "metrics": metrics,
            "analysis": analyse(df),
        }
        if source != "synthetic-fallback":
            CACHE[key] = bundle
        return bundle


def parse_coord_pair(raw_lat, raw_lon, raw_name, fallback=None):
    name = (raw_name or "").strip()[:100]
    if raw_lat is None and raw_lon is None:
        if fallback is not None:
            return fallback["name"], fallback["lat"], fallback["lon"], None
        return None, None, None, (jsonify({"error": "Both lat and lon are required."}), 400)
    if raw_lat is None or raw_lon is None:
        return None, None, None, (jsonify({"error": "Both lat and lon are required."}), 400)
    try:
        lat = float(raw_lat)
        lon = float(raw_lon)
    except ValueError:
        return None, None, None, (jsonify({"error": "Invalid lat/lon values."}), 400)
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None, None, (jsonify({"error": "lat/lon out of range."}), 400)
    if not name:
        name = f"{lat:.2f}, {lon:.2f}"
    return name, round(lat, 2), round(lon, 2), None


def parse_city_params():
    return parse_coord_pair(
        request.args.get("lat"),
        request.args.get("lon"),
        request.args.get("city"),
        fallback=DEFAULT_CITY,
    )


def parse_days_param(default=7):
    raw = request.args.get("days", str(default))
    try:
        days = int(raw)
    except ValueError:
        return default
    return max(1, min(30, days))


# ---------- 4. REPORT ----------
def report(city_name, lat, lon, bundle, live=None, smog=None):
    a, m = bundle["analysis"], bundle["metrics"]
    s = a["stats"]
    diag = m["diagnostics"]
    anom = compute_anomaly_alerts(bundle["df"], live)
    fc = make_forecast(bundle["df"], bundle["model"], 7)
    src_label = {
        "open-meteo": "Open-Meteo Historical Archive API",
        "cached-csv": "Open-Meteo Historical Archive API (cached CSV)",
        "synthetic-fallback": "Synthetic fallback data (Open-Meteo API unavailable)",
    }.get(bundle["source"], bundle["source"])

    bench_lines = "\n".join(
        f"| {r['name']} | {r['mae']} | {r['rmse']} | {r['r2']} | {r['delta_mae']:+} |"
        for r in m["comparison"]
    )
    alert_lines = "\n".join(f"- **[{al['level'].upper()}] {al['type']}:** {al['detail']}" for al in anom["alerts"])
    slice_lines = "\n".join(
        f"- {sl['label']}: **{sl['mae']} °C** MAE ({sl['count']} days)"
        for sl in diag["slices"] if sl["mae"] is not None
    )
    miss = diag["biggest_miss"]

    smog_block = ""
    if smog and smog.get("current"):
        sc = smog["current"]
        corr_lines = "\n".join(f"- {c['label']}: **r = {c['r']:+.2f}** ({c['note']})" for c in smog["correlations"])
        worst = smog["worst_window"]
        clean = smog["clean_window"]
        win_txt = ""
        if worst and clean:
            win_txt = f"- Worst window: **{worst['time']}** (PM2.5 {worst['pm25']} µg/m³, wind {worst['wind']} km/h)\n- Cleanest window: **{clean['time']}** (PM2.5 {clean['pm25']} µg/m³, wind {clean['wind']} km/h)\n"
        smog_block = f"""
## Weather × Air Quality Smog Trap Engine
- Live US AQI: **{sc['us_aqi']}** ({sc['aqi_label']}) | PM2.5: **{sc['pm25']} µg/m³** | PM10: **{sc['pm10']} µg/m³**
- Smog Trap Score: **{sc['trap_score']} / 100** (**{sc['trap_status']}**)
- Outdoor Verdict: {sc['verdict']}
{win_txt}### Live Weather–Pollution Correlations ({smog['hourly_hours']} aligned hours)
{corr_lines}
"""

    return f"""# Weather & Air-Quality Risk Intelligence Report: {city_name}

**Coordinates:** {lat}, {lon}
**Period:** {s['start_date']} to {s['end_date']} ({s['days']} days)
**Data source:** {src_label}
{smog_block}
## Climate Anomaly & Risk Summary
- Risk status: **{anom['risk_level'].upper()}**
- Seasonal normal (DOY ±15 days): **{anom['normal_tmean']} °C**
- Current/latest estimate: **{anom['today_est_tmean']} °C** ({anom['anomaly_c']:+} °C, {anom['percentile']}th percentile, z={anom['z_score']:+})
- Next 48h rain expected: **{anom['rain_48h_mm']} mm**
{alert_lines}

## Historical Key Findings
- Average daily temperature: **{s['avg_temp']} °C**
- Hottest day: **{s['hottest']} °C** on {s['hottest_date']}; coldest: **{s['coldest']} °C** on {s['coldest_date']}
- Rainy days (>1 mm): **{s['rainy_days']}**; wettest day: {s['wettest_day_mm']} mm; annual avg rain: {s['annual_rain_avg']} mm
- Linear temperature trend: **{s['trend_c_per_year']:+} °C/year**
- Longest historical dry spell: **{s['longest_dry_spell']} days**

## Multi-Model Benchmark (Time-Ordered 80/20 Split)
| Model | MAE (°C) | RMSE (°C) | R² | Δ MAE vs Baseline |
| --- | ---: | ---: | ---: | ---: |
{bench_lines}

Best model on MAE: **{diag['best_model']}**.

## Uncertainty & Error Diagnostics (Random Forest)
- 80% prediction interval coverage on test set: **{diag['coverage_pct']}%** (avg width: **{diag['avg_band_c']} °C**)
{slice_lines}
- Biggest miss: **{miss['date']}** (actual {miss['actual']} °C vs predicted {miss['predicted']} °C, error {miss['error']} °C, rain {miss['rain_mm']} mm)

## 7-Day ML Forecast (with 80% Uncertainty Band)
""" + "\n".join(f"- {d['date']}: **{d['tmean']} °C** (range {d['low']} – {d['high']} °C)" for d in fc) + """

## Limitations
Single coordinate per query, daily archive resolution, and recursive multi-day forecasts accumulate error. Not a substitute for official IMD or numerical weather prediction advisories.
"""


# ---------- 5. ROUTES ----------
@app.after_request
def disable_stale_cache(resp):
    resp.headers["Cache-Control"] = "no-store, max-age=0"
    return resp


@app.get("/api/cities")
def api_cities():
    return jsonify(POPULAR_CITIES)


@app.get("/api/reverse")
def api_reverse():
    _, lat, lon, err = parse_coord_pair(
        request.args.get("lat"), request.args.get("lon"), "location"
    )
    if err:
        return err
    try:
        import requests
        r = requests.get(
            "https://api.bigdatacloud.net/data/reverse-geocode-client",
            params={"latitude": lat, "longitude": lon, "localityLanguage": "en"},
            timeout=6,
        )
        r.raise_for_status()
        j = r.json()
        city = (j.get("city") or j.get("locality") or "").strip()
        state = (j.get("principalSubdivision") or "").strip()
        label = f"{city}, {state}" if city and state and city.lower() != state.lower() else (city or state or f"{lat:.2f}, {lon:.2f}")
        return jsonify({"name": label, "lat": lat, "lon": lon, "source": "gps-reverse"})
    except Exception as e:
        print("Reverse geocoding unavailable:", e)
        return jsonify({"name": f"{lat:.2f}, {lon:.2f}", "lat": lat, "lon": lon, "source": "coords-only"})


@app.get("/api/locate")
def api_locate():
    try:
        import ipaddress
        import requests
        forwarded = (request.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
        candidate_ip = forwarded or (request.remote_addr or "").strip()
        ip_suffix = ""
        try:
            parsed = ipaddress.ip_address(candidate_ip)
            if not (parsed.is_private or parsed.is_loopback or parsed.is_reserved):
                ip_suffix = f"{candidate_ip}"
        except ValueError:
            pass
        r = requests.get(f"https://ipwho.is/{ip_suffix}", timeout=5)
        r.raise_for_status()
        j = r.json()
        if j.get("success") and j.get("latitude") is not None and j.get("longitude") is not None:
            city = (j.get("city") or "").strip()
            region = (j.get("region") or "").strip()
            lat = round(float(j["latitude"]), 2)
            lon = round(float(j["longitude"]), 2)
            label = f"{city}, {region}" if city and region and city.lower() != region.lower() else (city or region or DEFAULT_CITY["name"])
            return jsonify({"name": label, "lat": lat, "lon": lon, "source": "ip"})
    except Exception as e:
        print("IP geolocation unavailable:", e)
    return jsonify({**DEFAULT_CITY, "source": "default"})


@app.get("/api/search")
def api_search():
    return jsonify(geocode_india(request.args.get("q", "")))


@app.get("/api/weather")
def api_weather():
    name, lat, lon, err = parse_city_params()
    if err:
        return err
    days = parse_days_param(7)
    bundle = get_bundle(lat, lon)
    live = fetch_live_weather(lat, lon)
    smog = fetch_smog_trap(lat, lon)
    return jsonify({
        "city": {"name": name, "lat": lat, "lon": lon},
        "source": bundle["source"],
        "live": live,
        "smog": smog,
        "anomaly": compute_anomaly_alerts(bundle["df"], live),
        "analysis": bundle["analysis"],
        "model": bundle["metrics"],
        "forecast": make_forecast(bundle["df"], bundle["model"], days),
    })


@app.get("/api/compare")
def api_compare():
    name_a, lat_a, lon_a, err_a = parse_coord_pair(
        request.args.get("lat1"), request.args.get("lon1"), request.args.get("city1"), fallback=POPULAR_CITIES[0]
    )
    if err_a:
        return err_a
    name_b, lat_b, lon_b, err_b = parse_coord_pair(
        request.args.get("lat2"), request.args.get("lon2"), request.args.get("city2"), fallback=POPULAR_CITIES[1]
    )
    if err_b:
        return err_b

    ba = get_bundle(lat_a, lon_a)
    bb = get_bundle(lat_b, lon_b)

    def summarize(name, lat, lon, b):
        s = b["analysis"]["stats"]
        return {
            "name": name,
            "lat": lat,
            "lon": lon,
            "avg_temp": s["avg_temp"],
            "hottest": s["hottest"],
            "coldest": s["coldest"],
            "rainy_days": s["rainy_days"],
            "annual_rain_avg": s["annual_rain_avg"],
            "trend_c_per_year": s["trend_c_per_year"],
            "longest_dry_spell": s["longest_dry_spell"],
            "best_model": b["metrics"]["diagnostics"]["best_model"],
            "rf_mae": b["metrics"]["mae"],
            "climatology_temp": b["analysis"]["climatology"]["tmean_avg"],
            "climatology_rain": b["analysis"]["climatology"]["rain_avg"],
        }

    return jsonify({
        "labels": ba["analysis"]["climatology"]["labels"],
        "city_a": summarize(name_a, lat_a, lon_a, ba),
        "city_b": summarize(name_b, lat_b, lon_b, bb),
    })


@app.get("/api/analysis")
def api_analysis():
    name, lat, lon, err = parse_city_params()
    if err:
        return err
    return jsonify(get_bundle(lat, lon)["analysis"])


@app.get("/api/model")
def api_model():
    name, lat, lon, err = parse_city_params()
    if err:
        return err
    return jsonify(get_bundle(lat, lon)["metrics"])


@app.get("/api/forecast")
def api_forecast():
    name, lat, lon, err = parse_city_params()
    if err:
        return err
    bundle = get_bundle(lat, lon)
    return jsonify(make_forecast(bundle["df"], bundle["model"], parse_days_param(7)))


@app.get("/report.md")
def report_md():
    name, lat, lon, err = parse_city_params()
    if err:
        return err
    bundle = get_bundle(lat, lon)
    live = fetch_live_weather(lat, lon)
    smog = fetch_smog_trap(lat, lon)
    safe_name = "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_") or "weather"
    return Response(
        report(name, lat, lon, bundle, live, smog),
        mimetype="text/markdown",
        headers={"Content-Disposition": f"attachment; filename={safe_name}_report.md"},
    )


@app.get("/")
def index():
    return render_template("index.html", cities=POPULAR_CITIES, default_city=DEFAULT_CITY)


if __name__ == "__main__":
    app.run(debug=True)
