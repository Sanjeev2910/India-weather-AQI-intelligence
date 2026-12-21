# India Weather & Air-Quality Smog Trap Intelligence

An end-to-end **Data Science + Flask** web application fusing **live Air Quality (`PM2.5`, `PM10`, `US AQI`)**, **live weather**, and a **5-year historical climate archive** with **multi-model ML benchmarking**, **80% prediction intervals**, **regime error diagnostics**, and **seasonal anomaly alerts** for any city or district across India.

## Standout Features

| Feature | What it demonstrates |
| --- | --- |
| **Weather × AQI Smog Trap Engine** | Fuses Open-Meteo Air Quality + hourly Weather (120 aligned hours) to compute a transparent **0–100 Smog Trap Score**, live **Pearson `r` driver correlations** (`Wind vs PM2.5`, `Temp vs PM2.5`, `Humidity vs PM2.5`), **worst vs cleanest outdoor window**, and an **outdoor activity verdict** |
| **Dual-Axis Dispersion Chart** | Visualizes hourly **PM2.5 spikes** directly against **wind speed drops** so atmospheric trapping / winter inversion is immediately visible |
| **All-India Auto-Location & Search** | Detects the user's area on open (Browser GPS reverse geocode → IP fallback), plus search across any Indian city or district and 18 quick-select presets |
| **Strict Time-Series ML Benchmark** | Chronological 80/20 split (no data leakage) comparing `Persistence (Baseline)`, `Ridge Regression`, `Random Forest`, and `Gradient Boosting` with MAE, RMSE, and R² |
| **Uncertainty Quantification** | Empirical **80% prediction intervals** (10th–90th percentile across 200 Random Forest trees) with test-set interval coverage % |
| **Model Failure Diagnostics** | Slices MAE by weather regime (`Dry`, `Rainy`, `Calm`, `Windy`) and highlights the single biggest miss with rainfall context |
| **Climate Anomaly & Risk Engine** | Compares today's weather against the city's own ±15 day-of-year historical window (`z-score`, percentile rank, Heatwave / Cold Wave / Heavy Rain / Warm Anomaly alerts, dry spell tracker) |
| **2-City Climate Comparison** | Side-by-side comparison modal across any two Indian cities (temperature climatology overlay, rainfall, warming trend, dry spell, ML error) |
| **Automated Markdown Report** | One-click downloadable `.md` report with Smog Trap analysis, correlations, risk summary, benchmark table, diagnostics, and 7-day forecast ranges |

## Quick Start

```powershell
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## API Endpoints

- `GET /` — Interactive Light/Dark bento dashboard
- `GET /api/locate` / `GET /api/reverse` — Auto user-location detection (IP fallback + GPS reverse geocoding)
- `GET /api/cities` — Preset list of 18 major Indian cities
- `GET /api/search?q=Jaipur` — Geocodes Indian cities/districts via Open-Meteo
- `GET /api/weather?city=...&lat=...&lon=...` — Combined live weather, **Smog Trap AQI fusion**, seasonal anomaly, archive EDA, multi-model benchmark, uncertainty diagnostics & ML forecast
- `GET /api/compare?city1=...&lat1=...&lon1=...&city2=...&lat2=...&lon2=...` — Side-by-side climate comparison
- `GET /report.md?city=...&lat=...&lon=...` — Downloadable Markdown intelligence report

## Data Sources

- [Open-Meteo](https://open-meteo.com/) Historical Archive, Forecast, Air Quality & Geocoding APIs (no API key required)
- [BigDataCloud](https://www.bigdatacloud.com/) reverse geocoding client & [ipwho.is](https://ipwho.is/) fallback

## Limitations

- Single coordinate point per query and daily archive resolution for long-term ML models.
- Smog Trap Score is a transparent weighted heuristic designed for interpretability, not a replacement for official CPCB/IMD advisories.
