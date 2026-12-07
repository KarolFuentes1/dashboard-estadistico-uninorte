"""
Estructura común de resultados para todas las pruebas de hipótesis.

Cada prueba devuelve un objeto ResultadoPrueba con los campos mínimos
exigidos (H0, H1, alfa, estadístico, gl, valor crítico, valor-p, IC,
tamaño del efecto, potencia, decisión, interpretación y supuestos).
"""
from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np
from scipy import stats

# Símbolos de la hipótesis alternativa
SIMBOLO = {"two-sided": "≠", "greater": ">", "less": "<"}
SIMBOLO_H0 = {"two-sided": "=", "greater": "≤", "less": "≥"}
NOMBRE_ALT = {"two-sided": "Bilateral", "greater": "Unilateral superior", "less": "Unilateral inferior"}


@dataclass
class ResultadoPrueba:
    prueba: str                       # Nombre de la prueba
    h0: str                           # Hipótesis nula
    h1: str                           # Hipótesis alternativa
    alfa: float                       # Nivel de significancia
    estadistico: float                # Valor del estadístico de prueba
    nombre_estadistico: str = ""      # Z, t, F, H, U, W, χ² ...
    gl: Any = None                    # Grados de libertad (número, tupla o None)
    valor_p: float = np.nan
    valor_critico: Any = None         # Límite(s) de la región de rechazo
    ic: Optional[tuple] = None        # Intervalo de confianza (li, ls)
    ic_parametro: str = ""            # Qué parámetro estima el IC
    efecto: Optional[float] = None    # Tamaño del efecto
    nombre_efecto: str = ""
    magnitud_efecto: str = ""         # pequeño / mediano / grande
    potencia: Optional[float] = None
    nota_potencia: str = ""
    alternativa: str = "two-sided"
    supuestos: list = field(default_factory=list)   # lista de textos
    interpretacion: str = ""
    distribucion_ref: Any = None      # objeto scipy (frozen) para graficar
    extra: dict = field(default_factory=dict)       # tablas adicionales
    ecuacion: str = ""                # Ecuación en LaTeX

    @property
    def rechaza(self) -> bool:
        return bool(self.valor_p < self.alfa)

    @property
    def decision(self) -> str:
        return "Se rechaza H₀" if self.rechaza else "No se rechaza H₀"

    def como_dict(self) -> dict:
        """Resumen plano (para tablas y exportación)."""
        def fmt(v):
            if v is None:
                return "—"
            if isinstance(v, (tuple, list)):
                return "; ".join(fmt(x) for x in v)
            if isinstance(v, (float, np.floating)):
                return f"{v:.4g}"
            return str(v)
        return {
            "Prueba": self.prueba,
            "H₀": self.h0,
            "H₁": self.h1,
            "α": self.alfa,
            f"Estadístico ({self.nombre_estadistico})": fmt(self.estadistico),
            "Grados de libertad": fmt(self.gl),
            "Valor crítico": fmt(self.valor_critico),
            "Valor-p": fmt(self.valor_p),
            "Intervalo de confianza": (f"{self.ic_parametro}: [{self.ic[0]:.4g}, {self.ic[1]:.4g}]"
                                       if self.ic is not None else "—"),
            "Tamaño del efecto": (f"{self.nombre_efecto} = {self.efecto:.4g} ({self.magnitud_efecto})"
                                  if self.efecto is not None and np.isfinite(self.efecto) else "—"),
            "Potencia": (f"{self.potencia:.3f} {self.nota_potencia}" if self.potencia is not None else "—"),
            "Decisión": self.decision,
            "Interpretación": self.interpretacion,
            "Supuestos": " | ".join(self.supuestos) if self.supuestos else "—",
        }


# ---------------------------------------------------------------------------
# Utilidades comunes
# ---------------------------------------------------------------------------
def criticos(dist, alternativa: str, alfa: float):
    """Valores críticos de una distribución de referencia (scipy frozen)."""
    if alternativa == "two-sided":
        return (float(dist.ppf(alfa / 2)), float(dist.ppf(1 - alfa / 2)))
    if alternativa == "greater":
        return float(dist.ppf(1 - alfa))
    return float(dist.ppf(alfa))


def p_desde_dist(dist, est, alternativa: str, simetrica=True):
    """Valor-p a partir del estadístico y la distribución bajo H0."""
    if alternativa == "greater":
        return float(dist.sf(est))
    if alternativa == "less":
        return float(dist.cdf(est))
    if simetrica:
        centro = float(dist.median())
        return float(min(1.0, 2 * dist.sf(centro + abs(est - centro))))
    return float(min(1.0, 2 * min(dist.cdf(est), dist.sf(est))))


def magnitud_d(d):
    """Clasificación de Cohen para d (o g)."""
    a = abs(d)
    return "despreciable" if a < 0.2 else "pequeño" if a < 0.5 else "mediano" if a < 0.8 else "grande"


def magnitud_r(r):
    a = abs(r)
    return "despreciable" if a < 0.1 else "pequeño" if a < 0.3 else "mediano" if a < 0.5 else "grande"


def magnitud_eta(e):
    return "despreciable" if e < 0.01 else "pequeño" if e < 0.06 else "mediano" if e < 0.14 else "grande"


def magnitud_v(v, gl_min=1):
    # Umbrales de Cohen para V de Cramér según gl* = min(r-1, c-1)
    lim = {1: (0.1, 0.3, 0.5), 2: (0.07, 0.21, 0.35), 3: (0.06, 0.17, 0.29)}.get(min(gl_min, 3))
    return "despreciable" if v < lim[0] else "pequeño" if v < lim[1] else "mediano" if v < lim[2] else "grande"


def texto_decision(res: ResultadoPrueba, contexto_rechazo: str, contexto_no_rechazo: str) -> str:
    """Conclusión automática redactada."""
    p = res.valor_p
    ptxt = "< 0.0001" if p < 1e-4 else f"= {p:.4f}"
    if res.rechaza:
        return (f"Con α = {res.alfa}, el valor-p {ptxt} es menor que α; se rechaza H₀. "
                f"Existe evidencia estadística suficiente para concluir que {contexto_rechazo}.")
    return (f"Con α = {res.alfa}, el valor-p {ptxt} es mayor o igual que α; no se rechaza H₀. "
            f"No hay evidencia estadística suficiente para concluir que {contexto_no_rechazo}. "
            f"Esto no demuestra que H₀ sea verdadera.")


def normal_std():
    return stats.norm()
