"""Módulo 8. Correlación (Pearson, Spearman, Kendall)."""
import numpy as np
import pandas as pd
from scipy import stats

from .resultado import ResultadoPrueba, SIMBOLO, magnitud_r, criticos, texto_decision


def _ic_fisher(r, n, alfa, se=None):
    se = se or 1 / np.sqrt(n - 3); z = np.arctanh(r); q = stats.norm.ppf(1 - alfa / 2)
    return (np.tanh(z - q * se), np.tanh(z + q * se))


def correlacion(x, y, metodo="pearson", alt="two-sided", alfa=0.05, rho_esp=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = ~(np.isnan(x) | np.isnan(y)); x, y = x[m], y[m]; n = len(x)
    if metodo == "pearson":
        res = stats.pearsonr(x, y, alternative=alt); r = res.statistic
        t = r * np.sqrt((n - 2) / (1 - r**2)); T = stats.t(n - 2)
        ic = tuple(res.confidence_interval(1 - alfa)) if alt == "two-sided" else _ic_fisher(r, n, 2 * alfa)
        est, nom, gl, dist, crit = t, "t", n - 2, T, criticos(T, alt, alfa)
        ec = r"r=\frac{\sum(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum(x_i-\bar x)^2\sum(y_i-\bar y)^2}},\ t=r\sqrt{\frac{n-2}{1-r^2}}"
        par, sup = "ρ (Pearson)", ["Relación lineal", "Normalidad bivariada (para la inferencia)", "Sin atípicos influyentes", "Pares independientes"]
    elif metodo == "spearman":
        res = stats.spearmanr(x, y, alternative=alt); r = res.statistic
        t = r * np.sqrt((n - 2) / (1 - r**2)); T = stats.t(n - 2)
        ic = _ic_fisher(r, n, alfa, se=np.sqrt((1 + r**2 / 2) / (n - 3)))  # Bonett & Wright (2000)
        est, nom, gl, dist, crit = t, "t (aprox.)", n - 2, T, criticos(T, alt, alfa)
        ec = r"r_s=1-\frac{6\sum d_i^2}{n(n^2-1)}\ \text{(sin empates)}"
        par, sup = "ρ_s (Spearman)", ["Relación monótona", "Pares independientes", "Variables al menos ordinales"]
    else:
        res = stats.kendalltau(x, y, alternative=alt); r = res.statistic
        z = 3 * r * np.sqrt(n * (n - 1)) / np.sqrt(2 * (2 * n + 5)); N = stats.norm()
        ic = _ic_fisher(r, n, alfa, se=np.sqrt(0.437 / (n - 4)))  # Fieller et al. (1957)
        est, nom, gl, dist, crit = z, "Z", None, N, criticos(N, alt, alfa)
        ec = r"\tau=\frac{n_c-n_d}{\binom{n}{2}},\ Z=\frac{3\tau\sqrt{n(n-1)}}{\sqrt{2(2n+5)}}"
        par, sup = "τ (Kendall)", ["Relación monótona", "Pares independientes", "Robusta ante atípicos y empates"]
    # potencia (aprox. Fisher z) para ρ especificado
    re = rho_esp if rho_esp is not None else r
    q = stats.norm.ppf(1 - alfa / 2) if alt == "two-sided" else stats.norm.ppf(1 - alfa)
    pot = stats.norm.cdf(abs(np.arctanh(re)) * np.sqrt(n - 3) - q)
    R = ResultadoPrueba(f"Correlación de {metodo.capitalize()}", "ρ = 0 (no hay asociación)", f"ρ {SIMBOLO[alt]} 0",
                        alfa, est, nom, gl, float(res.pvalue), crit, ic, par, r, "Coeficiente", magnitud_r(r),
                        float(pot), f"(aprox. Fisher-z, ρ = {re:.3f})", alt, distribucion_ref=dist, ecuacion=ec)
    R.supuestos = sup; R.extra["n"] = n; R.extra["r² (coef. determinación)"] = r**2
    R.interpretacion = texto_decision(R, f"existe correlación {'positiva' if r > 0 else 'negativa'} ({par} = {r:.3f})",
                                      "existe correlación entre las variables")
    return R
