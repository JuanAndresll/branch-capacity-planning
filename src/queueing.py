"""Teoría de colas (Erlang C) y simulación de eventos discretos (SimPy).

Erlang C asume llegadas Poisson, servicio exponencial y cola infinita sin abandono.
La simulación relaja el supuesto de servicio (lognormal con CV configurable) y permite
dotación de personal distinta en cada hora, por lo que sirve para validar los planes.
"""
from __future__ import annotations

import math

import numpy as np
import simpy

from .config import MAX_OCCUPANCY, SERVICE_CV, TARGET_SL, THRESHOLD_MIN


# --------------------------------------------------------------------------- #
# Erlang C
# --------------------------------------------------------------------------- #
def erlang_c(c: int, a: float) -> float:
    """Probabilidad de que un cliente espere (fórmula de Erlang C).

    c: número de asesores; a: carga ofrecida en erlangs (lambda * tiempo medio de servicio).
    Se calcula vía Erlang B (recursión estable numéricamente).
    """
    if c <= 0:
        return 1.0
    if a <= 0:
        return 0.0
    if a >= c:
        return 1.0
    b = 1.0
    for n in range(1, c + 1):
        b = a * b / (n + a * b)
    return c * b / (c - a * (1.0 - b))


def service_level(lam_per_hour: float, mean_service_min: float, c: int, threshold_min: float = THRESHOLD_MIN) -> float:
    """P(espera <= umbral) bajo Erlang C."""
    a = lam_per_hour * mean_service_min / 60.0
    if lam_per_hour <= 0:
        return 1.0
    if c <= 0 or a >= c:
        return 0.0
    return 1.0 - erlang_c(c, a) * math.exp(-(c - a) * threshold_min / mean_service_min)


def required_agents(
    lam_per_hour: float,
    mean_service_min: float,
    target_sl: float = TARGET_SL,
    threshold_min: float = THRESHOLD_MIN,
    max_occupancy: float = MAX_OCCUPANCY,
    min_agents: int = 1,
) -> int:
    """Menor número de asesores que cumple el nivel de servicio y el tope de ocupación."""
    a = lam_per_hour * mean_service_min / 60.0
    c = max(min_agents, int(math.floor(a)) + 1)
    while True:
        if a / c <= max_occupancy and service_level(lam_per_hour, mean_service_min, c, threshold_min) >= target_sl:
            return c
        c += 1


# --------------------------------------------------------------------------- #
# Simulación SimPy
# --------------------------------------------------------------------------- #
def _lognormal_params(mean: float, cv: float) -> tuple[float, float]:
    sigma2 = math.log(1.0 + cv**2)
    return math.log(mean) - sigma2 / 2.0, math.sqrt(sigma2)


def simulate_day(
    hourly_arrivals: list[int],
    staff_by_hour: list[int],
    mean_service_min: float,
    rng: np.random.Generator,
    cv: float = SERVICE_CV,
    threshold_min: float = THRESHOLD_MIN,
) -> dict[str, float]:
    """Simula un día de atención.

    hourly_arrivals: llegadas observadas en cada franja de 1 hora (se distribuyen
        uniformemente dentro de la hora, que es lo que implica un proceso Poisson).
    staff_by_hour: asesores disponibles en cada franja (puede variar por hora).

    Los cambios de dotación se modelan con una PriorityResource de capacidad = máximo de
    asesores: un "controlador" ocupa (con prioridad máxima) los puestos que no están
    trabajando en esa hora. Un asesor que está atendiendo termina a su cliente antes de
    salir, como pasaría en una sucursal real. Tras el cierre se liberan todos los puestos
    para atender a quienes ya estaban en la fila.
    """
    assert len(hourly_arrivals) == len(staff_by_hour)
    max_c = max(staff_by_hour)
    env = simpy.Environment()
    desk = simpy.PriorityResource(env, capacity=max_c)
    mu, sigma = _lognormal_params(mean_service_min, cv)
    waits: list[float] = []
    busy = [0.0]

    def controller():
        blockers: list = []
        for c in staff_by_hour:
            for req in blockers:
                if req.triggered:
                    desk.release(req)
                else:
                    req.cancel()
            blockers = [desk.request(priority=-1) for _ in range(max_c - c)]
            yield env.timeout(60.0)
        for req in blockers:
            if req.triggered:
                desk.release(req)
            else:
                req.cancel()

    def customer():
        arrived = env.now
        with desk.request(priority=0) as req:
            yield req
            waits.append(env.now - arrived)
            service = float(rng.lognormal(mu, sigma))
            busy[0] += service
            yield env.timeout(service)

    def arrivals_process(times: np.ndarray):
        for t in times:
            yield env.timeout(t - env.now)
            env.process(customer())

    times = np.sort(
        np.concatenate([h * 60.0 + rng.uniform(0.0, 60.0, n) for h, n in enumerate(hourly_arrivals)] or [np.array([])])
    )
    env.process(controller())
    env.process(arrivals_process(times))
    env.run()

    w = np.asarray(waits)
    agent_hours = float(sum(staff_by_hour))
    n = len(w)
    return {
        "customers": n,
        "sl": float(np.mean(w <= threshold_min)) if n else 1.0,
        "wait_sum": float(w.sum()),
        "over_threshold": int(np.sum(w > threshold_min)) if n else 0,
        "wait_list": w,
        "busy_min": busy[0],
        "agent_hours": agent_hours,
        "occupancy": busy[0] / (agent_hours * 60.0) if agent_hours else 0.0,
    }
