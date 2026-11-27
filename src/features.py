"""Variables de calendario compartidas por el generador sintético y los modelos."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .config import OPEN_HOURS

_OPEN_SLOTS = {(dow, h) for dow, hours in OPEN_HOURS.items() for h in hours}


def payday_distance(ts: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    """Días al pago de quincena más cercano (el 15 y el último día del mes)."""
    ts = pd.DatetimeIndex(ts)
    day = ts.day.to_numpy()
    dim = ts.days_in_month.to_numpy()
    return np.minimum.reduce([np.abs(day - 15), dim - day, day])


def add_calendar_features(df: pd.DataFrame, holidays: set[date]) -> pd.DataFrame:
    """Agrega columnas de calendario a un DataFrame con la columna `ts` (hora local, naive)."""
    out = df.copy()
    ts = pd.DatetimeIndex(out["ts"])
    out["date"] = ts.normalize()
    out["hour"] = ts.hour
    out["dow"] = ts.dayofweek
    out["dom"] = ts.day
    out["month"] = ts.month

    hol = pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in holidays))
    is_hol = out["date"].isin(hol)
    out["is_holiday"] = is_hol.astype(int)
    out["pre_holiday"] = (out["date"] + pd.Timedelta(days=1)).isin(hol).astype(int)
    out["post_holiday"] = (out["date"] - pd.Timedelta(days=1)).isin(hol).astype(int)

    out["days_to_payday"] = payday_distance(ts)
    out["payday_prox"] = np.exp(-(out["days_to_payday"] ** 2) / (2 * 1.5**2))

    in_schedule = [(d, h) in _OPEN_SLOTS for d, h in zip(out["dow"], out["hour"])]
    out["is_open"] = (np.array(in_schedule) & ~is_hol.to_numpy()).astype(int)
    return out
