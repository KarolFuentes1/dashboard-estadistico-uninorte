"""Módulo 6. Proporciones y datos categóricos."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.power import GofChisquarePower

from .resultado import ResultadoPrueba, magnitud_v, texto_decision


def tabla_desde_observaciones(df, fila, col):
    return pd.crosstab(df[fila], df[col])


def chi2_tabla(tabla: pd.DataFrame, alfa=0.05, tipo="independencia"):
    """Chi-cuadrado de independencia u homogeneidad (mismo cálculo, distinto diseño)."""
    O = tabla.to_numpy(float); r_, c_ = O.shape; n = O.sum()
    corr = (r_ == 2 and c_ == 2)
    chi, p, gl, E = stats.chi2_contingency(O, correction=corr)
    chi_sin = stats.chi2_contingency(O, correction=False)[0]
    E = pd.DataFrame(E, index=tabla.index, columns=tabla.columns)
    res_std = (tabla - E) / np.sqrt(E)  # residuos de Pearson
    fi = O.sum(1, keepdims=True) / n; cj = O.sum(0, keepdims=True) / n
    res_aj = pd.DataFrame((O - E.to_numpy()) / np.sqrt(E.to_numpy() * (1 - fi) * (1 - cj)),
                          index=tabla.index, columns=tabla.columns)  # residuos estandarizados ajustados
    k = min(r_, c_) - 1
    V = np.sqrt(chi_sin / (n * k))
    w = np.sqrt(chi_sin / n)
    pot = GofChisquarePower().power(effect_size=w, nobs=n, alpha=alfa, n_bins=gl + 1)
    D = stats.chi2(gl)
    if tipo == "independencia":
        h0, h1 = "Las variables fila y columna son independientes", "Existe asociación entre las variables"
        ctx = "existe asociación entre las variables"
    else:
        h0, h1 = "Las distribuciones de la variable columna son iguales en todas las poblaciones (filas)", \
                 "Al menos una población tiene una distribución diferente"
        ctx = "las poblaciones difieren en la distribución de la variable"
    r = ResultadoPrueba(f"Chi-cuadrado de {tipo}" + (" (corrección de Yates)" if corr else ""), h0, h1, alfa, chi, "χ²",
                        gl, p, float(D.ppf(1 - alfa)), efecto=V, nombre_efecto="V de Cramér",
                        magnitud_efecto=magnitud_v(V, k), potencia=pot, nota_potencia=f"(w de Cohen = {w:.3f})",
                        alternativa="greater", distribucion_ref=D,
                        ecuacion=r"\chi^2=\sum_i\sum_j\frac{(O_{ij}-E_{ij})^2}{E_{ij}},\ E_{ij}=\frac{R_iC_j}{n},\ gl=(r-1)(c-1)")
    pct = (E.to_numpy() < 5).mean() * 100
    r.supuestos = [f"Frecuencias esperadas ≥ 5: {100-pct:.0f}% de celdas cumple "
                   f"{'✓' if pct <= 20 and E.to_numpy().min() >= 1 else '✗ — use Fisher exacta o agrupe categorías'}",
                   "Observaciones independientes (cada unidad en una sola celda)"]
    r.extra.update({"Observadas": tabla, "Esperadas": E, "Residuos de Pearson": res_std,
                    "Residuos estandarizados ajustados": res_aj,
                    "Contribución al χ² (%)": ((tabla - E) ** 2 / E) / chi_sin * 100})
    if r_ == 2 and c_ == 2:
        r.extra["Medidas 2×2"] = medidas_2x2(O, alfa)
    r.interpretacion = texto_decision(r, ctx, ctx) + " Celdas con |residuo ajustado| > 1.96 contribuyen significativamente."
    return r


def medidas_2x2(O, alfa=0.05):
    """Riesgo relativo y odds ratio con IC (fila 1 = expuestos, col 1 = evento)."""
    a, b, c, d = np.asarray(O, float).ravel()
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    z = stats.norm.ppf(1 - alfa / 2)
    rr = (a / (a + b)) / (c / (c + d)); se_rr = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    OR = a * d / (b * c); se_or = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return pd.DataFrame({"Medida": ["Riesgo relativo (RR)", "Odds ratio (OR)"], "Valor": [rr, OR],
                         "IC LI": [rr * np.exp(-z * se_rr), OR * np.exp(-z * se_or)],
                         "IC LS": [rr * np.exp(z * se_rr), OR * np.exp(z * se_or)]})


def multiples_proporciones(exitos, totales, nombres=None, alfa=0.05):
    exitos, totales = np.asarray(exitos), np.asarray(totales)
    nombres = nombres or [f"G{i+1}" for i in range(len(exitos))]
    tabla = pd.DataFrame({"Éxito": exitos, "Fracaso": totales - exitos}, index=nombres)
    r = chi2_tabla(tabla, alfa, "homogeneidad")
    r.prueba = "Comparación de múltiples proporciones (χ² de homogeneidad)"
    r.h0 = "p₁ = p₂ = … = pₖ"; r.h1 = "Al menos una proporción es diferente"
    ic = [proportion_confint(e, t, alfa, "wilson") for e, t in zip(exitos, totales)]
    r.extra["Proporciones"] = pd.DataFrame({"Grupo": nombres, "x": exitos, "n": totales, "p̂": exitos / totales,
                                            "IC LI (Wilson)": [i[0] for i in ic], "IC LS (Wilson)": [i[1] for i in ic]})
    r.interpretacion = texto_decision(r, "al menos una proporción poblacional difiere", "las proporciones poblacionales difieren")
    return r


def chi2_bondad_categorica(observadas, probs, alfa=0.05, params_estimados=0):
    O = np.asarray(observadas, float); n = O.sum(); E = n * np.asarray(probs, float) / np.sum(probs)
    chi = ((O - E) ** 2 / E).sum(); gl = len(O) - 1 - params_estimados; D = stats.chi2(gl); p = D.sf(chi)
    r = ResultadoPrueba("Chi-cuadrado de bondad de ajuste (categorías)", "Las proporciones siguen el modelo especificado",
                        "Las proporciones difieren del modelo", alfa, chi, "χ²", gl, p, float(D.ppf(1 - alfa)),
                        alternativa="greater", distribucion_ref=D, ecuacion=r"\chi^2=\sum\frac{(O_i-E_i)^2}{E_i}")
    r.interpretacion = texto_decision(r, "las frecuencias no siguen el modelo", "las frecuencias no siguen el modelo")
    return r
