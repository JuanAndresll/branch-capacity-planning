"""Fuentes de datos externas (APIs públicas, sin scraping).

- Nager.Date      -> festivos oficiales de Colombia (https://date.nager.at)
- Open-Meteo      -> lluvia diaria histórica por ciudad (https://open-meteo.com)
- datos.gov.co    -> catálogo y datasets abiertos vía Socrata (SODA API)

Todas las funciones cachean la respuesta en data/raw/ y, si la red falla,
degradan a una alternativa offline para que el pipeline siempre pueda correr.

Uso desde consola para explorar datasets abiertos:
    python -m src.data_sources discover "oficinas"
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from .config import TIMEZONE

log = logging.getLogger(__name__)
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
TIMEOUT = 30


def _get_json(url: str, params: dict | None = None, headers: dict | None = None):
    resp = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------- #
# Festivos
# --------------------------------------------------------------------------- #
def get_holidays(years: list[int], country: str = "CO", offline: bool = False) -> set[date]:
    """Festivos oficiales. API Nager.Date; fallback: paquete `holidays` (offline)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    found: set[date] = set()
    for year in years:
        cache = RAW_DIR / f"holidays_{country}_{year}.json"
        data = None
        if cache.exists():
            data = json.loads(cache.read_text())
        elif not offline:
            try:
                data = _get_json(f"https://date.nager.at/api/v3/PublicHolidays/{year}/{country}")
                cache.write_text(json.dumps(data))
            except Exception as exc:  # red caída, límite de tasa, etc.
                log.warning("Nager.Date no disponible para %s (%s); uso fallback offline.", year, type(exc).__name__)
        if data is not None:
            found.update(date.fromisoformat(item["date"]) for item in data)
        else:
            import holidays as holidays_lib

            found.update(holidays_lib.country_holidays(country, years=year).keys())
    return found


# --------------------------------------------------------------------------- #
# Clima
# --------------------------------------------------------------------------- #
def get_daily_rain(lat: float, lon: float, start: date, end: date, offline: bool = False) -> pd.Series:
    """Precipitación diaria (mm) desde Open-Meteo. Devuelve Series indexada por fecha.

    Fallback offline: serie de ceros (el modelo simplemente ignora la lluvia).
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"rain_{lat:.2f}_{lon:.2f}_{start}_{end}.csv"
    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["date"])
        return df.set_index("date")["rain_mm"]
    if not offline:
        try:
            payload = _get_json(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "start_date": start.isoformat(),
                    "end_date": end.isoformat(),
                    "daily": "precipitation_sum",
                    "timezone": TIMEZONE,
                },
            )
            df = pd.DataFrame(
                {"date": pd.to_datetime(payload["daily"]["time"]), "rain_mm": payload["daily"]["precipitation_sum"]}
            )
            df["rain_mm"] = df["rain_mm"].fillna(0.0)
            df.to_csv(cache, index=False)
            return df.set_index("date")["rain_mm"]
        except Exception as exc:
            log.warning("Open-Meteo no disponible (%s); asumo lluvia = 0.", type(exc).__name__)
    idx = pd.date_range(start, end, freq="D")
    return pd.Series(0.0, index=idx, name="rain_mm")


# --------------------------------------------------------------------------- #
# datos.gov.co (Socrata)
# --------------------------------------------------------------------------- #
def discover_datasets(query: str, limit: int = 10) -> pd.DataFrame:
    """Busca datasets en el catálogo de datos.gov.co (Socrata Discovery API)."""
    payload = _get_json(
        "https://api.us.socrata.com/api/catalog/v1",
        params={
            "domains": "www.datos.gov.co",
            "search_context": "www.datos.gov.co",
            "q": query,
            "only": "dataset",
            "limit": limit,
        },
    )
    rows = [
        {
            "id": r["resource"]["id"],
            "name": r["resource"]["name"],
            "updated": r["resource"].get("updatedAt", "")[:10],
            "link": r.get("link", ""),
        }
        for r in payload.get("results", [])
    ]
    return pd.DataFrame(rows)


def fetch_socrata(dataset_id: str, limit: int = 5000, where: str | None = None, app_token: str | None = None) -> pd.DataFrame:
    """Descarga filas de un dataset de datos.gov.co vía SODA. El app token es opcional."""
    params: dict = {"$limit": limit}
    if where:
        params["$where"] = where
    headers = {"X-App-Token": app_token} if app_token else None
    data = _get_json(f"https://www.datos.gov.co/resource/{dataset_id}.json", params=params, headers=headers)
    return pd.DataFrame(data)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "discover":
        pd.set_option("display.max_colwidth", 80, "display.width", 200)
        print(discover_datasets(" ".join(sys.argv[2:])).to_string(index=False))
    else:
        print('Uso: python -m src.data_sources discover "palabra clave"')
