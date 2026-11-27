"""Planes de dotación y comparación de escenarios.

Se planea con el PRONÓSTICO y se evalúa con las llegadas REALES (simulación SimPy),
de modo que el efecto del error de pronóstico queda incluido en los resultados.

Escenarios (para una sucursal y el periodo de prueba):
  1. Base                : dotación fija de k asesores todo el día (k = promedio del plan Erlang).
  2. +1 ventanilla       : base con un asesor adicional todo el día.
  3. Turnos escalonados  : plan Erlang C por hora (80% en < 10 min), con pronóstico del GB.
  4. Mismo costo         : mismas horas-asesor que la base, repartidas según la demanda pronosticada.
  5. Objetivo exigente   : plan Erlang C con 90% en < 5 min.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COST_PER_AGENT_HOUR_COP, THRESHOLD_MIN
from .queueing import required_agents, simulate_day


def erlang_plan(forecast_hours: np.ndarray, mean_service_min: float, target_sl=0.80, threshold=10.0) -> list[int]:
    """Asesores por hora según Erlang C a partir de la demanda pronosticada (clientes/hora)."""
    return [required_agents(max(float(l), 0.0), mean_service_min, target_sl, threshold) for l in forecast_hours]


def budget_plan(forecast_hours: np.ndarray, total_agent_hours: int) -> list[int]:
    """Reparte `total_agent_hours` entre las horas del día proporcionalmente a la demanda (mín. 1)."""
    n = len(forecast_hours)
    total_agent_hours = max(total_agent_hours, n)
    weights = np.asarray(forecast_hours, float)
    weights = weights / weights.sum() if weights.sum() > 0 else np.full(n, 1 / n)
    raw = weights * (total_agent_hours - n)            # lo que sobra tras asignar 1 a cada hora
    plan = np.floor(raw).astype(int)
    remainder = int(total_agent_hours - n - plan.sum())
    for i in np.argsort(-(raw - plan))[:remainder]:    # método del mayor resto
        plan[i] += 1
    return (plan + 1).tolist()


def evaluate_plans(
    day_table: pd.DataFrame,
    mean_service_min: float,
    seed: int = 7,
    replications: int = 3,
    cost_per_hour: float = COST_PER_AGENT_HOUR_COP,
) -> pd.DataFrame:
    """Compara escenarios.

    day_table: filas = franjas horarias abiertas, con columnas `date`, `hour`, `arrivals`
        (reales) y `pred_gb` (pronóstico).
    """
    days = [(d, g.sort_values("hour")) for d, g in day_table.groupby("date")]
    rng = np.random.default_rng(seed)

    # Dotación fija "actual": promedio del plan Erlang sobre todas las franjas.
    all_plans = [erlang_plan(g["pred_gb"].to_numpy(), mean_service_min) for _, g in days]
    base_k = int(round(np.mean([np.mean(p) for p in all_plans])))

    def plan_for(name: str, g: pd.DataFrame) -> list[int]:
        f = g["pred_gb"].to_numpy()
        n = len(f)
        if name == "1. Base (dotación fija)":
            return [base_k] * n
        if name == "2. +1 ventanilla":
            return [base_k + 1] * n
        if name == "3. Turnos escalonados (Erlang C)":
            return erlang_plan(f, mean_service_min)
        if name == "4. Escalonado, mismo costo que base":
            return budget_plan(f, base_k * n)
        if name == "5. Objetivo exigente (90% en <5 min)":
            return erlang_plan(f, mean_service_min, target_sl=0.90, threshold=5.0)
        raise KeyError(name)

    names = [
        "1. Base (dotación fija)",
        "2. +1 ventanilla",
        "3. Turnos escalonados (Erlang C)",
        "4. Escalonado, mismo costo que base",
        "5. Objetivo exigente (90% en <5 min)",
    ]
    rows = []
    for name in names:
        cust = over = 0
        wait_sum = busy = agent_h = 0.0
        waits_all: list[np.ndarray] = []
        daily_sl = []
        for _ in range(replications):
            for _, g in days:
                r = simulate_day(g["arrivals"].astype(int).tolist(), plan_for(name, g), mean_service_min, rng)
                cust += r["customers"]
                over += r["over_threshold"]
                wait_sum += r["wait_sum"]
                busy += r["busy_min"]
                agent_h += r["agent_hours"]
                waits_all.append(r["wait_list"])
                daily_sl.append(r["sl"])
        waits = np.concatenate(waits_all)
        n_runs = replications * len(days)
        rows.append(
            {
                "Escenario": name,
                "Horas-asesor/día": agent_h / n_runs,
                f"Nivel de servicio (<{THRESHOLD_MIN:.0f} min)": 1 - over / cust,
                "Espera promedio (min)": wait_sum / cust,
                "Espera P90 (min)": float(np.percentile(waits, 90)),
                "Ocupación": busy / (agent_h * 60.0),
                "Días que cumplen 80%/10min": float(np.mean(np.array(daily_sl) >= 0.80)),
                "Costo/día (COP)": agent_h / n_runs * cost_per_hour,
                "Costo por cliente (COP)": agent_h * cost_per_hour / cust,
            }
        )
    return pd.DataFrame(rows)


def staffing_heatmap(test: pd.DataFrame, branch_id: str, mean_service_min: float) -> pd.DataFrame:
    """Plan Erlang promedio (asesores) por día de la semana y hora, para un mapa de calor."""
    t = test[(test["branch_id"] == branch_id) & (test["is_open"] == 1)].copy()
    t["agents"] = [required_agents(float(l), mean_service_min) for l in t["pred_gb"]]
    return t.pivot_table(index="dow", columns="hour", values="agents", aggfunc="mean")
