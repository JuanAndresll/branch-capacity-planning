"""Parámetros del proyecto. Todo lo que sea un supuesto de negocio vive aquí."""
from dataclasses import dataclass

TIMEZONE = "America/Bogota"


@dataclass(frozen=True)
class Branch:
    branch_id: str
    city: str
    lat: float
    lon: float
    hourly_base: float       # clientes/hora en una hora "normal" (antes de efectos)
    mean_service_min: float  # tiempo medio de atención por cliente (minutos)


# Sucursales sintéticas ubicadas en ciudades reales (el clima y los festivos sí son reales).
BRANCHES = [
    Branch("BOG-01", "Bogotá",       4.7110, -74.0721, 38, 6.5),
    Branch("MED-01", "Medellín",     6.2442, -75.5812, 32, 6.0),
    Branch("CAL-01", "Cali",         3.4516, -76.5320, 27, 6.2),
    Branch("BAQ-01", "Barranquilla", 10.9685, -74.7813, 24, 5.8),
    Branch("BGA-01", "Bucaramanga",  7.1193, -73.1227, 18, 5.5),
]

# Horario de atención (hora de inicio de cada franja de 1 hora). 0 = lunes ... 6 = domingo.
OPEN_HOURS = {
    0: range(8, 16), 1: range(8, 16), 2: range(8, 16), 3: range(8, 16), 4: range(8, 16),  # lun-vie 8-16
    5: range(9, 12),                                                                      # sáb 9-12
    6: range(0),                                                                          # dom cerrado
}

# Objetivo de nivel de servicio: 80% de clientes atendidos en menos de 10 minutos.
TARGET_SL = 0.80
THRESHOLD_MIN = 10.0
MAX_OCCUPANCY = 0.88          # límite para que los asesores no queden saturados
SERVICE_CV = 0.8              # coeficiente de variación del tiempo de servicio

# Supuesto de costo (editar con datos reales de la organización): COP por hora-asesor cargada.
COST_PER_AGENT_HOUR_COP = 30_000

TEST_DAYS = 56                # últimas 8 semanas como conjunto de prueba
