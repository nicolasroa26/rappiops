"""Single source of truth for the data schema exposed to the agent.

Pure constants (no data loading, no I/O) so it can be imported from anywhere
without circular imports. Everything the agent is allowed to know about the
data — tables, dimensions, weeks, metric semantics — is declared here.
"""
from __future__ import annotations

from dataclasses import dataclass

# Oldest -> newest. L0W is the current week, L8W is 8 weeks ago.
WEEKS: tuple[str, ...] = tuple(f"L{i}W" for i in range(8, -1, -1))

COUNTRIES: dict[str, str] = {
    "AR": "Argentina",
    "BR": "Brasil",
    "CL": "Chile",
    "CO": "Colombia",
    "CR": "Costa Rica",
    "EC": "Ecuador",
    "MX": "México",
    "PE": "Perú",
    "UY": "Uruguay",
}

ZONE_TYPES: tuple[str, ...] = ("Wealthy", "Non Wealthy")
PRIORITIZATIONS: tuple[str, ...] = ("High Priority", "Prioritized", "Not Prioritized")

# Dimensions the agent may group by. Keys are the public names, values the real columns.
GROUP_DIMENSIONS: dict[str, str] = {
    "COUNTRY": "COUNTRY",
    "CITY": "CITY",
    "ZONE": "ZONE",
    "ZONE_TYPE": "ZONE_TYPE",
    "ZONE_PRIORITIZATION": "ZONE_PRIORITIZATION",
}

# Pseudo-metric that maps to the `orders` table instead of `input_metrics`.
ORDERS = "Orders"


@dataclass(frozen=True)
class MetricSpec:
    name: str
    description: str
    unit: str                       # "ratio" | "currency_per_order" | "count"
    higher_is_better: bool
    valid_min: float | None = None  # values outside [valid_min, valid_max] are flagged
    valid_max: float | None = None


_RATIO = dict(unit="ratio", valid_min=0.0, valid_max=1.0)

METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("% PRO Users Who Breakeven",
               "Usuarios Pro cuyo valor generado ya cubrió el costo de su membresía / total usuarios Pro",
               higher_is_better=True, **_RATIO),
    MetricSpec("% Restaurants Sessions With Optimal Assortment",
               "Sesiones con al menos 40 restaurantes / total de sesiones",
               higher_is_better=True, **_RATIO),
    MetricSpec("Gross Profit UE",
               "Margen bruto por orden (unidad monetaria anonimizada; puede ser negativo)",
               unit="currency_per_order", higher_is_better=True),
    MetricSpec("Lead Penetration",
               "Tiendas habilitadas / (prospectos + habilitadas + salieron de Rappi)",
               higher_is_better=True, **_RATIO),
    MetricSpec("MLTV Top Verticals Adoption",
               "Usuarios con órdenes en varias verticales / total de usuarios",
               higher_is_better=True, **_RATIO),
    MetricSpec("Non-Pro PTC > OP",
               "Conversión de usuarios No Pro de 'Proceed to Checkout' a 'Order Placed'",
               higher_is_better=True, **_RATIO),
    MetricSpec("Perfect Orders",
               "Órdenes sin cancelaciones, defectos ni demoras / total de órdenes",
               higher_is_better=True, **_RATIO),
    MetricSpec("Pro Adoption (Last Week Status)",
               "Usuarios con suscripción Pro / total de usuarios de Rappi",
               higher_is_better=True, **_RATIO),
    MetricSpec("Restaurants Markdowns / GMV",
               "Descuentos en órdenes de restaurantes / GMV de restaurantes. MENOR ES MEJOR",
               higher_is_better=False, **_RATIO),
    MetricSpec("Restaurants SS > ATC CVR",
               "Conversión en restaurantes de 'Select Store' a 'Add to Cart'",
               higher_is_better=True, **_RATIO),
    MetricSpec("Restaurants SST > SS CVR",
               "% de usuarios que tras elegir la vertical restaurantes eligen un restaurante concreto",
               higher_is_better=True, **_RATIO),
    MetricSpec("Retail SST > SS CVR",
               "% de usuarios que tras elegir supermercados eligen una tienda concreta",
               higher_is_better=True, **_RATIO),
    MetricSpec("Turbo Adoption",
               "Usuarios que compran en Turbo / usuarios con tiendas Turbo disponibles",
               higher_is_better=True, **_RATIO),
    MetricSpec(ORDERS,
               "Número de órdenes de la zona en la semana (tabla `orders`)",
               unit="count", higher_is_better=True, valid_min=0.0),
)

METRIC_BY_NAME: dict[str, MetricSpec] = {m.name: m for m in METRICS}

# Friendly names the agent / users commonly use -> canonical metric name.
METRIC_ALIASES: dict[str, str] = {
    "pro adoption": "Pro Adoption (Last Week Status)",
    "ordenes": "Orders",
    "órdenes": "Orders",
    "orders": "Orders",
    "pedidos": "Orders",
    "gross profit": "Gross Profit UE",
    "gpue": "Gross Profit UE",
    "perfect order": "Perfect Orders",
    "perfect orders": "Perfect Orders",
    "lead penetration": "Lead Penetration",
    "markdowns": "Restaurants Markdowns / GMV",
}

# Max rows ever returned to the model in one call.
MAX_ROWS = 50
