"""Generador de llegadas de clientes a sucursales (datos SINTÉTICOS).

Los datos transaccionales reales de un banco no son públicos, así que la demanda
se simula con una intensidad horaria que combina efectos reales y documentables:

    lambda = base * perfil_hora * efecto_día_semana * quincena * festivos
             * lluvia * mes * tendencia * choque_diario

Los festivos (Nager.Date) y la lluvia (Open-Meteo) vienen de APIs reales; los
coeficientes son supuestos razonables, no mediciones. Las llegadas son Poisson
dado lambda.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .config import Branch
from .features import add_calendar_features

HOUR_PROFILE = {8: 0.80, 9: 1.00, 10: 1.15, 11: 1.25, 12: 1.10, 13: 0.90, 14: 1.05, 15: 1.20}
SAT_PROFILE = {9: 0.85, 10: 1.10, 11: 0.80}
DOW_EFFECT = {0: 1.15, 1: 0.95, 2: 0.90, 3: 0.95, 4: 1.10, 5: 0.85, 6: 1.0}
MONTH_EFFECT = {12: 1.12, 1: 1.05}


def generate_demand(
    branches: list[Branch],
    start: date,
    end: date,
    holidays: set[date],
    rain_by_city: dict[str, pd.Series],
    seed: int = 42,
) -> pd.DataFrame:
    """Devuelve una grilla horaria completa (incluye horas cerradas con llegadas = 0)."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    frames = []
    for b in branches:
        df = add_calendar_features(pd.DataFrame({"ts": ts}), holidays)
        df.insert(0, "branch_id", b.branch_id)
        df["city"] = b.city

        rain = rain_by_city[b.city].reindex(df["date"]).fillna(0.0).to_numpy()
        df["rain_mm"] = rain

        profile = np.where(
            df["dow"] == 5,
            df["hour"].map(SAT_PROFILE),
            df["hour"].map(HOUR_PROFILE),
        ).astype(float)
        profile = np.nan_to_num(profile, nan=0.0)

        dow = df["dow"].map(DOW_EFFECT).to_numpy()
        payday = 1.0 + 0.50 * df["payday_prox"].to_numpy()
        holiday = 1.0 + 0.20 * df["pre_holiday"].to_numpy() + 0.15 * df["post_holiday"].to_numpy()
        rain_eff = 1.0 - 0.01 * np.minimum(rain, 20.0)
        month = df["month"].map(MONTH_EFFECT).fillna(1.0).to_numpy()
        years = (df["date"] - df["date"].iloc[0]).dt.days.to_numpy() / 365.25
        trend = 1.0 - 0.04 * years  # migración gradual a canales digitales

        # Choque diario compartido por todas las horas del día (días "buenos" y "malos").
        day_ids, day_idx = np.unique(df["date"].to_numpy(), return_inverse=True)
        shock = np.exp(rng.normal(0.0, 0.07, size=len(day_ids)))[day_idx]

        lam = b.hourly_base * profile * dow * payday * holiday * rain_eff * month * trend * shock
        lam = lam * df["is_open"].to_numpy()
        df["lambda_true"] = lam
        df["arrivals"] = rng.poisson(lam)
        df["mean_service_min"] = b.mean_service_min
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
