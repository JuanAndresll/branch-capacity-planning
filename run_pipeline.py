"""Pipeline completo: APIs -> demanda sintética -> pronóstico -> Erlang C -> simulación -> escenarios.

    python run_pipeline.py                 # usa las APIs (festivos y lluvia reales)
    python run_pipeline.py --offline       # sin red: festivos con `holidays`, lluvia = 0
    python run_pipeline.py --focus-branch MED-01 --years 3
"""
from __future__ import annotations

import argparse
import logging
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import BRANCHES, TEST_DAYS, THRESHOLD_MIN
from src.data_sources import get_daily_rain, get_holidays
from src.forecasting import run_forecast_comparison
from src.scenarios import evaluate_plans, staffing_heatmap
from src.synthetic import generate_demand

DAY_NAMES = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def last_sunday_before(days_back: int = 7) -> date:
    d = date.today() - timedelta(days=days_back)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--years", type=int, default=2, help="años de historia sintética (default 2)")
    p.add_argument("--end", type=date.fromisoformat, default=None, help="último día (domingo). Default: último domingo hace >= 7 días")
    p.add_argument("--focus-branch", default="BOG-01", help="sucursal para el análisis de escenarios")
    p.add_argument("--test-days", type=int, default=TEST_DAYS, help="días de prueba (múltiplo de 7)")
    p.add_argument("--replications", type=int, default=3, help="réplicas de simulación por escenario")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--offline", action="store_true", help="no llamar APIs externas")
    p.add_argument("--out", default="outputs")
    return p.parse_args()


def plot_forecasts(daily: pd.DataFrame, test: pd.DataFrame, branch: str, out: Path):
    d = daily[(daily["branch_id"] == branch) & daily["open"]].sort_values("date")
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))
    axes[0].plot(d["date"], d["actual"], "k-", lw=1.5, label="Real")
    axes[0].plot(d["date"], d["pred_naive"], ":", label="Naive (lag 7d)")
    axes[0].plot(d["date"], d["pred_sarimax"], "--", label="SARIMAX")
    axes[0].plot(d["date"], d["pred_gb"], "-", label="Gradient Boosting")
    axes[0].set(title=f"{branch}: clientes por día (periodo de prueba)", ylabel="Clientes")
    axes[0].legend(ncol=4)

    t = test[(test["branch_id"] == branch) & (test["is_open"] == 1)]
    last = t["date"].unique()[-6:]
    t = t[t["date"].isin(last)].reset_index(drop=True)
    axes[1].plot(t.index, t["arrivals"], "k.-", label="Real")
    axes[1].plot(t.index, t["pred_gb"], "r.-", label="Gradient Boosting")
    axes[1].set(title="Última semana: clientes por hora (solo horas abiertas)", xlabel="Franja horaria consecutiva", ylabel="Clientes/hora")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "01_forecast.png", dpi=140)
    plt.close(fig)


def plot_heatmap(pivot: pd.DataFrame, branch: str, out: Path):
    fig, ax = plt.subplots(figsize=(9, 4))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(pivot.columns)), [f"{h}:00" for h in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [DAY_NAMES[i] for i in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.iloc[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9)
    ax.set_title(f"{branch}: asesores requeridos (Erlang C, 80% en <10 min)")
    fig.colorbar(im, ax=ax, label="Asesores")
    fig.tight_layout()
    fig.savefig(out / "02_staffing_heatmap.png", dpi=140)
    plt.close(fig)


def plot_scenarios(res: pd.DataFrame, branch: str, out: Path):
    sl_col = f"Nivel de servicio (<{THRESHOLD_MIN:.0f} min)"
    labels = [s.split(".")[0] for s in res["Escenario"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(labels, res[sl_col] * 100)
    axes[0].axhline(80, color="r", ls="--", lw=1)
    axes[0].set(title="Nivel de servicio (%)", ylim=(0, 100))
    axes[1].bar(labels, res["Espera P90 (min)"])
    axes[1].set(title="Espera P90 (min)")
    axes[2].bar(labels, res["Costo/día (COP)"] / 1e3)
    axes[2].set(title="Costo diario (miles COP)")
    for ax in axes:
        ax.set_xlabel("Escenario")
    fig.suptitle(f"{branch}: comparación de escenarios (1 = base)")
    fig.tight_layout()
    fig.savefig(out / "03_scenarios.png", dpi=140)
    plt.close(fig)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    end = args.end or last_sunday_before(7)
    start = end - timedelta(days=7 * 52 * args.years - 1)  # empieza en lunes
    print(f"Periodo: {start} -> {end}  (offline={args.offline})")

    # 1) Datos externos (APIs)
    holidays = get_holidays(list(range(start.year, end.year + 1)), offline=args.offline)
    rain = {b.city: get_daily_rain(b.lat, b.lon, start, end, offline=args.offline) for b in BRANCHES}

    # 2) Demanda sintética
    demand = generate_demand(BRANCHES, start, end, holidays, rain, seed=args.seed)
    demand.to_csv(out / "demand_synthetic.csv", index=False)
    print(f"Demanda sintética: {len(demand):,} filas, {demand['arrivals'].sum():,} llegadas")

    # 3) Pronóstico
    test, daily, table = run_forecast_comparison(demand, args.test_days, seed=args.seed)
    table.to_csv(out / "forecast_metrics.csv", index=False)
    print("\n=== Comparación de modelos (últimas semanas, 1 semana adelante) ===")
    print(table.round(2).to_string(index=False))

    # 4) Escenarios para la sucursal foco
    branch = next(b for b in BRANCHES if b.branch_id == args.focus_branch)
    day_table = test[(test["branch_id"] == branch.branch_id) & (test["is_open"] == 1)][["date", "hour", "arrivals", "pred_gb"]]
    scen = evaluate_plans(day_table, branch.mean_service_min, seed=args.seed, replications=args.replications)
    scen.to_csv(out / "scenarios.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n=== Escenarios en {branch.branch_id} ({len(day_table['date'].unique())} días de prueba) ===")
    print(scen.round(3).to_string(index=False))

    # 5) Gráficos
    plot_forecasts(daily, test, branch.branch_id, out)
    plot_heatmap(staffing_heatmap(test, branch.branch_id, branch.mean_service_min), branch.branch_id, out)
    plot_scenarios(scen, branch.branch_id, out)
    print(f"\nListo. Resultados y gráficos en {out.resolve()}")


if __name__ == "__main__":
    main()
