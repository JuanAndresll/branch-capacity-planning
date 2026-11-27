# Planeación de capacidad para una red de sucursales

**Problema de negocio:** una sucursal con dotación fija de asesores sufre filas largas en horas pico
(quincena, lunes, vísperas de festivo) y tiene asesores ociosos el resto del tiempo. Este proyecto
pronostica la demanda por hora, calcula cuántos asesores hacen falta para cumplir un nivel de servicio
objetivo (**80% de clientes atendidos en menos de 10 minutos**) y compara escenarios operativos por
tiempo de espera y costo.

## Resultados de ejemplo (BOG-01, 46 días de prueba, datos sintéticos)

| Escenario | Horas-asesor/día | Servicio (<10 min) | Espera P90 | Costo/día |
|---|---|---|---|---|
| 1. Dotación fija (base) | 42,8 | 88,5% | 11,3 min | $1,28 M |
| 2. +1 ventanilla | 49,9 | 98,8% | 3,0 min | $1,50 M |
| 3. Turnos escalonados (Erlang C) | 41,6 | 96,7% | 5,2 min | $1,25 M |
| 4. Escalonado, mismo costo que base | 42,8 | 91,2% | 9,0 min | $1,28 M |
| 5. Objetivo exigente (90% en <5 min) | 48,0 | 99,8% | 1,9 min | $1,44 M |

Pronóstico diario a 1 semana (WAPE): naive 25,4% · SARIMAX 8,4% · Gradient Boosting 8,1%.

> Estas cifras salen de **demanda simulada** y de supuestos de costo; sirven para mostrar la metodología,
> no para decidir dotación real. Con datos reales los números cambiarán.

## Pipeline

```
APIs públicas ──► demanda sintética ──► pronóstico ──► Erlang C ──► simulación SimPy ──► escenarios
(festivos, lluvia)   (Poisson)         (naive/SARIMAX/GB)  (asesores/hora)  (cola real)     (servicio vs costo)
```

1. **Datos externos (APIs, sin scraping):** festivos de Colombia (Nager.Date) y lluvia diaria por ciudad
   (Open-Meteo). Si la red falla, el pipeline cae a la librería `holidays` y a lluvia = 0.
   `python -m src.data_sources discover "oficinas"` busca datasets abiertos en datos.gov.co (API Socrata).
2. **Demanda sintética:** los datos transaccionales de un banco no son públicos. Se simulan llegadas
   Poisson por hora con efecto de hora, día de semana, quincena, festivos, lluvia, mes y tendencia.
3. **Pronóstico:** naive estacional vs SARIMAX (diario) vs Gradient Boosting (horario, modelo global).
   Horizonte de 1 semana, rezagos ≥ 7 días, sin fuga de información.
4. **Dotación:** Erlang C por hora con tope de ocupación de 88%.
5. **Simulación (SimPy):** servicio lognormal, dotación variable por hora, evaluada con las llegadas reales
   (el error de pronóstico queda incluido en el resultado).
6. **Escenarios:** servicio, esperas, ocupación y costo.

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py                      # con APIs
python run_pipeline.py --offline            # sin red
python run_pipeline.py --focus-branch MED-01 --years 3
pytest -q
```

Salidas en `outputs/`: `forecast_metrics.csv`, `scenarios.csv`, `demand_synthetic.csv` y tres gráficos.

## Estructura

```
run_pipeline.py        # orquestación y gráficos
src/config.py          # sucursales, horarios, objetivo de servicio, costo (supuestos editables)
src/data_sources.py    # Nager.Date, Open-Meteo, datos.gov.co
src/synthetic.py       # generador de demanda
src/features.py        # variables de calendario
src/forecasting.py     # naive / SARIMAX / Gradient Boosting
src/queueing.py        # Erlang C + simulación SimPy
src/scenarios.py       # planes de dotación y comparación
tests/                 # Erlang C vs fórmulas conocidas, simulación vs teoría, parseo de APIs
```

## Limitaciones

- Demanda sintética: los coeficientes son supuestos, no mediciones.
- Erlang C ignora abandono de clientes y asume servicio exponencial; la simulación usa lognormal.
- Se usa lluvia observada; en producción habría que usar el pronóstico del clima.
- El costo por hora-asesor (30.000 COP) es un supuesto en `src/config.py`.
- Un solo tipo de transacción; en la práctica hay colas y tiempos de servicio por tipo de trámite.

## Extensiones posibles

Abandono de clientes, varias colas por tipo de trámite, optimización de turnos con programación entera,
calibración con datos reales de una sucursal, y pronóstico del clima en lugar de lluvia observada.
