"""Pronóstico de demanda: baseline ingenuo vs SARIMAX vs Gradient Boosting.

Protocolo de evaluación (sin fuga de información):
- Horizonte: 1 semana hacia adelante. Todos los rezagos usados son >= 168 h.
- Train: todo menos las últimas `test_days` (múltiplo de 7). Test: esas últimas semanas.
- SARIMAX (diario): parámetros ajustados una vez en train; cada semana se actualiza el
  estado con lo observado (`append(refit=False)`) y se pronostica la siguiente.
- Gradient Boosting (horario, modelo global para todas las sucursales): entrenado una vez.
- La comparación entre modelos se hace a nivel DIARIO (donde SARIMAX es natural); el
  pronóstico horario del GB es el que alimenta la planeación de personal.

Nota: se usa la lluvia observada como regresor. En producción habría que usar el
pronóstico meteorológico (Open-Meteo también lo ofrece), lo que añade algo de error.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

LAGS = (168, 336, 504, 672)
GB_FEATURES = [
    "branch_idx", "hour", "dow", "dom", "month",
    "days_to_payday", "payday_prox", "pre_holiday", "post_holiday", "rain_mm",
    "lag_168", "lag_336", "lag_504", "lag_672", "lag_mean4",
]
SARIMAX_EXOG = ["payday_prox", "pre_holiday", "post_holiday", "rain_mm", "december"]


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "WAPE_%": float(100 * np.sum(np.abs(err)) / np.sum(np.abs(y_true))),
        "Sesgo_%": float(100 * np.sum(err) / np.sum(y_true)),
    }


# --------------------------------------------------------------------------- #
# Gradient Boosting horario
# --------------------------------------------------------------------------- #
def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rezagos semanales sobre la grilla horaria completa. Las horas cerradas son NaN."""
    out = df.sort_values(["branch_id", "ts"]).reset_index(drop=True)
    out["branch_idx"] = out["branch_id"].astype("category").cat.codes
    y = out["arrivals"].where(out["is_open"] == 1)
    grouped = y.groupby(out["branch_id"])
    for lag in LAGS:
        out[f"lag_{lag}"] = grouped.shift(lag)
    out["lag_mean4"] = out[[f"lag_{l}" for l in LAGS]].mean(axis=1, skipna=True)
    return out


def fit_gradient_boosting(train: pd.DataFrame, seed: int = 42) -> HistGradientBoostingRegressor:
    train = train[train["is_open"] == 1]
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.06,
        max_iter=400,
        max_leaf_nodes=24,
        min_samples_leaf=40,
        l2_regularization=1.0,
        categorical_features=[GB_FEATURES.index("branch_idx")],
        random_state=seed,
    )
    model.fit(train[GB_FEATURES], train["arrivals"])
    return model


# --------------------------------------------------------------------------- #
# SARIMAX diario
# --------------------------------------------------------------------------- #
def _daily_frame(df_branch: pd.DataFrame) -> pd.DataFrame:
    g = df_branch.groupby("date")
    daily = pd.DataFrame(
        {
            "arrivals": g["arrivals"].sum(),
            "open_slots": g["is_open"].sum(),
            "payday_prox": g["payday_prox"].first(),
            "pre_holiday": g["pre_holiday"].first(),
            "post_holiday": g["post_holiday"].first(),
            "rain_mm": g["rain_mm"].first(),
            "month": g["month"].first(),
        }
    )
    daily["december"] = (daily["month"] == 12).astype(int)
    daily["y"] = daily["arrivals"].where(daily["open_slots"] > 0)  # días cerrados = NaN
    return daily


def sarimax_rolling_forecast(df_branch: pd.DataFrame, test_days: int) -> pd.DataFrame:
    """Pronóstico diario a 1 semana con SARIMAX y actualización semanal de estado."""
    daily = _daily_frame(df_branch)
    train, test = daily.iloc[:-test_days], daily.iloc[-test_days:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train["y"], exog=train[SARIMAX_EXOG], order=(1, 0, 1), seasonal_order=(1, 1, 1, 7),
            enforce_stationarity=False, enforce_invertibility=False,
        )
        res = model.fit(disp=False, maxiter=200)
        preds = []
        for i in range(0, test_days, 7):
            week = test.iloc[i : i + 7]
            fc = res.forecast(steps=len(week), exog=week[SARIMAX_EXOG])
            preds.append(fc)
            res = res.append(week["y"], exog=week[SARIMAX_EXOG], refit=False)
    pred = pd.concat(preds)
    out = pd.DataFrame({"date": test.index, "actual": test["arrivals"].to_numpy(), "open": test["open_slots"].to_numpy() > 0})
    out["pred_sarimax"] = np.clip(pred.to_numpy(), 0, None)
    return out


# --------------------------------------------------------------------------- #
# Orquestación
# --------------------------------------------------------------------------- #
def run_forecast_comparison(demand: pd.DataFrame, test_days: int, seed: int = 42):
    """Devuelve (hourly_test, daily_test, tabla_métricas)."""
    df = add_lag_features(demand)
    cutoff = df["ts"].max().normalize() - pd.Timedelta(days=test_days - 1)
    train, test = df[df["ts"] < cutoff], df[df["ts"] >= cutoff].copy()

    gb = fit_gradient_boosting(train, seed=seed)
    test["pred_gb"] = np.clip(gb.predict(test[GB_FEATURES]), 0, None) * test["is_open"]
    test["pred_naive"] = test["lag_168"].fillna(test["lag_mean4"]).fillna(0.0) * test["is_open"]

    daily_parts = []
    for bid, g in demand.groupby("branch_id"):
        sar = sarimax_rolling_forecast(g.sort_values("ts"), test_days)
        sar.insert(0, "branch_id", bid)
        daily_parts.append(sar)
    daily = pd.concat(daily_parts, ignore_index=True)

    hourly_daily = test.groupby(["branch_id", "date"])[["pred_gb", "pred_naive"]].sum().reset_index()
    daily = daily.merge(hourly_daily, on=["branch_id", "date"], how="left")

    open_days = daily[daily["open"]]
    rows = []
    for name, col in [("Naive estacional (lag 7d)", "pred_naive"), ("SARIMAX diario", "pred_sarimax"), ("Gradient Boosting", "pred_gb")]:
        m = metrics(open_days["actual"], open_days[col])
        rows.append({"Modelo": name, "Nivel": "diario", **m})
    open_hours = test[test["is_open"] == 1]
    for name, col in [("Naive estacional (lag 7d)", "pred_naive"), ("Gradient Boosting", "pred_gb")]:
        rows.append({"Modelo": name, "Nivel": "horario", **metrics(open_hours["arrivals"], open_hours[col])})
    return test, daily, pd.DataFrame(rows)
