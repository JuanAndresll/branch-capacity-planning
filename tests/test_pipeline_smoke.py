from datetime import date

import pandas as pd

from src.config import BRANCHES
from src.features import add_calendar_features
from src.forecasting import run_forecast_comparison
from src.synthetic import generate_demand


def test_calendar_and_demand():
    hol = {date(2026, 1, 1), date(2026, 1, 12)}
    start, end = date(2025, 9, 1), date(2026, 2, 1)
    rain = {b.city: pd.Series(0.0, index=pd.date_range(start, end)) for b in BRANCHES}
    d = generate_demand(BRANCHES[:2], start, end, hol, rain, seed=1)
    assert d.loc[d["date"] == "2026-01-01", "arrivals"].sum() == 0      # festivo: cerrado
    assert d.loc[d["dow"] == 6, "arrivals"].sum() == 0                  # domingo: cerrado
    assert d.loc[d["is_open"] == 1, "arrivals"].sum() > 0
    assert (d.groupby("branch_id")["is_open"].sum() > 0).all()


def test_forecast_beats_naive():
    start, end = date(2024, 11, 18), date(2026, 3, 1)  # lunes -> domingo
    hol = {date(2025, 1, 1), date(2025, 12, 25), date(2026, 1, 1)}
    rain = {b.city: pd.Series(0.0, index=pd.date_range(start, end)) for b in BRANCHES}
    d = generate_demand(BRANCHES[:2], start, end, hol, rain, seed=3)
    _, _, table = run_forecast_comparison(d, test_days=28)
    daily = table[table["Nivel"] == "diario"].set_index("Modelo")["WAPE_%"]
    assert daily["Gradient Boosting"] < daily["Naive estacional (lag 7d)"]
    assert daily["SARIMAX diario"] < daily["Naive estacional (lag 7d)"]
