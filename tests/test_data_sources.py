"""Prueba el parseo de las APIs con respuestas simuladas (formato documentado de cada API)."""
from datetime import date

import pandas as pd

from src import data_sources as ds


def test_holidays_parse_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "RAW_DIR", tmp_path)
    calls = []

    def fake(url, params=None, headers=None):
        calls.append(url)
        return [{"date": "2026-01-01", "localName": "Año Nuevo"}, {"date": "2026-01-12", "localName": "Reyes Magos"}]

    monkeypatch.setattr(ds, "_get_json", fake)
    assert ds.get_holidays([2026]) == {date(2026, 1, 1), date(2026, 1, 12)}
    ds.get_holidays([2026])  # segunda llamada: sale del caché
    assert len(calls) == 1


def test_rain_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "RAW_DIR", tmp_path)
    monkeypatch.setattr(
        ds, "_get_json",
        lambda url, params=None, headers=None: {"daily": {"time": ["2026-01-01", "2026-01-02"], "precipitation_sum": [3.2, None]}},
    )
    s = ds.get_daily_rain(4.7, -74.0, date(2026, 1, 1), date(2026, 1, 2))
    assert s.loc["2026-01-01"] == 3.2 and s.loc["2026-01-02"] == 0.0


def test_fallbacks_when_api_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(ds, "RAW_DIR", tmp_path)

    def boom(*a, **k):
        raise ConnectionError("sin red")

    monkeypatch.setattr(ds, "_get_json", boom)
    assert date(2026, 12, 25) in ds.get_holidays([2026])                      # fallback `holidays`
    rain = ds.get_daily_rain(4.7, -74.0, date(2026, 1, 1), date(2026, 1, 3))  # fallback ceros
    assert (rain == 0).all() and len(rain) == 3


def test_discover_parse(monkeypatch):
    payload = {"results": [{"resource": {"id": "abcd-1234", "name": "Oficinas", "updatedAt": "2025-05-19T10:00:00Z"}, "link": "https://x"}]}
    monkeypatch.setattr(ds, "_get_json", lambda url, params=None, headers=None: payload)
    df = ds.discover_datasets("oficinas")
    assert isinstance(df, pd.DataFrame) and df.loc[0, "id"] == "abcd-1234"
