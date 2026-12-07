"""Módulo 3. Pruebas de hipótesis para una muestra."""
import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestPower, NormalIndPower
from statsmodels.stats.proportion import proportion_confint, proportion_effectsize

from .resultado import (ResultadoPrueba, SIMBOLO, SIMBOLO_H0, criticos, p_desde_dist,
                        magnitud_d, magnitud_r, texto_decision)

ALT_SM = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}


def _ic_media(xbar, ee, q_lo, q_hi, alt):
    if alt == "two-sided":
        return (xbar - q_hi * ee, xbar - q_lo * ee)
    if alt == "greater":
        return (xbar - q_hi * ee, np.inf)
    return (-np.inf, xbar - q_lo * ee)


def prueba_z(x, mu0, sigma, alt="two-sided", alfa=0.05, d_esp=None):
    """Z para la media con σ conocida."""
    x = np.asarray(x, float); n = len(x); xbar = x.mean()
    ee = sigma / np.sqrt(n)
    z = (xbar - mu0) / ee
    N = stats.norm()
    p = p_desde_dist(N, z, alt)
    qa = N.ppf(1 - alfa / 2) if alt == "two-sided" else N.ppf(1 - alfa)
    ic = (xbar - qa * ee, xbar + qa * ee) if alt == "two-sided" else ((xbar - qa * ee, np.inf) if alt == "greater" else (-np.inf, xbar + qa * ee))
    d = (xbar - mu0) / sigma
    de = d_esp if d_esp is not None else d
    pot = NormalIndPower().power(effect_size=abs(de), nobs1=n, alpha=alfa, ratio=0,
                                 alternative="two-sided" if alt == "two-sided" else "larger")
    r = ResultadoPrueba("Z para la media (σ conocida)", f"μ {SIMBOLO_H0[alt]} {mu0}", f"μ {SIMBOLO[alt]} {mu0}",
                        alfa, z, "Z", None, p, criticos(N, alt, alfa), ic, "μ", d, "d de Cohen", magnitud_d(d),
                        pot, f"(d = {de:.3f})", alt, distribucion_ref=N,
                        ecuacion=r"Z=\frac{\bar{x}-\mu_0}{\sigma/\sqrt{n}}")
    r.supuestos = ["σ poblacional conocida", "Normalidad o n grande (TLC)", "Observaciones independientes"]
    r.interpretacion = texto_decision(r, f"la media poblacional es {SIMBOLO[alt]} {mu0}",
                                      f"la media poblacional es {SIMBOLO[alt]} {mu0}")
    return r


def prueba_t(x, mu0, alt="two-sided", alfa=0.05, d_esp=None):
    """t de Student para una muestra."""
    x = np.asarray(x, float); n = len(x); xbar = x.mean(); s = x.std(ddof=1)
    ee = s / np.sqrt(n); t = (xbar - mu0) / ee
    T = stats.t(n - 1)
    p = p_desde_dist(T, t, alt)
    q = T.ppf(1 - alfa / 2) if alt == "two-sided" else T.ppf(1 - alfa)
    ic = (xbar - q * ee, xbar + q * ee) if alt == "two-sided" else ((xbar - q * ee, np.inf) if alt == "greater" else (-np.inf, xbar + q * ee))
    d = (xbar - mu0) / s
    de = d_esp if d_esp is not None else d
    pot = TTestPower().power(effect_size=abs(de), nobs=n, alpha=alfa,
                             alternative="two-sided" if alt == "two-sided" else "larger")
    r = ResultadoPrueba("t de Student para una muestra", f"μ {SIMBOLO_H0[alt]} {mu0}", f"μ {SIMBOLO[alt]} {mu0}",
                        alfa, t, "t", n - 1, p, criticos(T, alt, alfa), ic, "μ", d, "d de Cohen", magnitud_d(d),
                        pot, f"(d = {de:.3f})", alt, distribucion_ref=T,
                        ecuacion=r"t=\frac{\bar{x}-\mu_0}{s/\sqrt{n}},\quad gl=n-1")
    sw = stats.shapiro(x)[1] if n >= 3 else np.nan
    r.supuestos = [f"Normalidad (Shapiro-Wilk p = {sw:.4f}{' ✓' if sw >= alfa else ' ✗ — considere Wilcoxon'})",
                   "Observaciones independientes", "σ desconocida (se estima con s)"]
    r.interpretacion = texto_decision(r, f"la media poblacional es {SIMBOLO[alt]} {mu0}",
                                      f"la media poblacional es {SIMBOLO[alt]} {mu0}")
    return r


def wilcoxon_una(x, m0, alt="two-sided", alfa=0.05, d_esp=None):
    """Wilcoxon de rangos con signo (localización / pseudomediana)."""
    x = np.asarray(x, float); dif = x - m0; dif = dif[dif != 0]; n = len(dif)
    res = stats.wilcoxon(dif, alternative=alt, method="approx", correction=False, zero_method="wilcox")
    rk = stats.rankdata(np.abs(dif))
    wpos = rk[dif > 0].sum()
    mu = n * (n + 1) / 4
    _, cnt = np.unique(np.abs(dif), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cnt**3 - cnt).sum() / 48
    z = (wpos - mu) / np.sqrt(var)
    p = res.pvalue
    if n <= 50:  # valor-p exacto si no hay empates
        try:
            p = stats.wilcoxon(dif, alternative=alt, method="exact").pvalue
        except Exception:
            pass
    rbis = z / np.sqrt(n)  # r = Z/√n
    # IC de Hodges-Lehmann para la pseudomediana (promedios de Walsh)
    w = (x[:, None] + x[None, :]) / 2
    walsh = np.sort(w[np.triu_indices(len(x))])
    za = stats.norm.ppf(1 - alfa / 2)
    nn = len(x); k = int(np.floor(nn * (nn + 1) / 4 - za * np.sqrt(nn * (nn + 1) * (2 * nn + 1) / 24)))
    k = max(k, 0)
    ic = (walsh[k], walsh[-k - 1]) if len(walsh) > 2 * k else None
    de = d_esp if d_esp is not None else (x.mean() - m0) / x.std(ddof=1)
    pot = TTestPower().power(effect_size=abs(de), nobs=n * 3 / np.pi, alpha=alfa,
                             alternative="two-sided" if alt == "two-sided" else "larger")
    N = stats.norm()
    r = ResultadoPrueba("Wilcoxon de rangos con signo (una muestra)",
                        f"Pseudomediana {SIMBOLO_H0[alt]} {m0}", f"Pseudomediana {SIMBOLO[alt]} {m0}",
                        alfa, z, "Z (W⁺ estandarizado)", None, p, criticos(N, alt, alfa), ic,
                        "Pseudomediana (Hodges-Lehmann, bilateral)", rbis, "r = Z/√n", magnitud_r(rbis), pot,
                        "(aprox. ERA = 3/π ≈ 0.955 respecto a t)", alt, distribucion_ref=N,
                        ecuacion=r"W^+=\sum_{d_i>0} R_i,\quad Z=\frac{W^+-n(n+1)/4}{\sqrt{n(n+1)(2n+1)/24}}")
    r.extra["W⁺"] = wpos; r.extra["n efectivo (sin ceros)"] = n
    r.supuestos = ["Distribución simétrica alrededor de la mediana (si no, evalúa pseudomediana)",
                   "Observaciones independientes", "Variable al menos de intervalo"]
    r.interpretacion = texto_decision(r, f"la mediana (localización) es {SIMBOLO[alt]} {m0}",
                                      f"la mediana (localización) es {SIMBOLO[alt]} {m0}")
    return r


def signos(x, m0, alt="two-sided", alfa=0.05):
    """Prueba de los signos para la mediana (binomial exacta)."""
    x = np.asarray(x, float); d = x - m0
    npos, nneg = int((d > 0).sum()), int((d < 0).sum()); n = npos + nneg
    p = stats.binomtest(npos, n, 0.5, alternative=alt).pvalue
    B = stats.binom(n, 0.5)
    # IC exacto de la mediana por estadísticos de orden
    xs = np.sort(x); nn = len(x)
    k = int(stats.binom.ppf(alfa / 2, nn, 0.5))
    while k > 0 and stats.binom.cdf(k - 1, nn, 0.5) * 2 > alfa:
        k -= 1
    ic = (xs[max(k - 1, 0)], xs[min(nn - k, nn - 1)]) if k >= 1 else None
    # Potencia exacta suponiendo P(X>m0) = proporción observada
    ph = npos / n if n else 0.5
    ks = np.arange(n + 1)
    pv = np.array([stats.binomtest(int(k), n, 0.5, alternative=alt).pvalue for k in ks])
    pot = stats.binom.pmf(ks[pv < alfa], n, ph).sum()
    g = ph - 0.5
    r = ResultadoPrueba("Prueba de los signos", f"Mediana {SIMBOLO_H0[alt]} {m0}", f"Mediana {SIMBOLO[alt]} {m0}",
                        alfa, npos, "S⁺ (n.º de signos +)", None, p, criticos(B, alt, alfa), ic,
                        "Mediana (exacto por estadísticos de orden)", g, "g de Cohen (p̂ − 0.5)",
                        "pequeño" if abs(g) < 0.15 else "mediano" if abs(g) < 0.25 else "grande",
                        float(pot), f"(exacta, P(+) = {ph:.3f})", alt, distribucion_ref=B,
                        ecuacion=r"S^+\sim \text{Binomial}(n,\,0.5)\ \text{bajo } H_0")
    r.extra.update({"n⁺": npos, "n⁻": nneg, "empates (descartados)": int((d == 0).sum())})
    r.supuestos = ["Observaciones independientes", "Solo requiere variable continua (sin supuesto de forma)"]
    r.interpretacion = texto_decision(r, f"la mediana poblacional es {SIMBOLO[alt]} {m0}",
                                      f"la mediana poblacional es {SIMBOLO[alt]} {m0}")
    return r


def chi2_varianza(x, s0_2, alt="two-sided", alfa=0.05, razon_esp=None):
    """Chi-cuadrado para la varianza."""
    x = np.asarray(x, float); n = len(x); s2 = x.var(ddof=1)
    chi = (n - 1) * s2 / s0_2
    C = stats.chi2(n - 1)
    p = p_desde_dist(C, chi, alt, simetrica=False)
    if alt == "two-sided":
        ic = ((n - 1) * s2 / C.ppf(1 - alfa / 2), (n - 1) * s2 / C.ppf(alfa / 2))
    elif alt == "greater":
        ic = ((n - 1) * s2 / C.ppf(1 - alfa), np.inf)
    else:
        ic = (0, (n - 1) * s2 / C.ppf(alfa))
    razon = s2 / s0_2
    re = razon_esp if razon_esp is not None else razon
    crit = criticos(C, alt, alfa)
    if alt == "greater":
        pot = C.sf(crit / re) if False else stats.chi2.sf(crit / re, n - 1)
    elif alt == "less":
        pot = stats.chi2.cdf(crit / re, n - 1)
    else:
        pot = stats.chi2.cdf(crit[0] / re, n - 1) + stats.chi2.sf(crit[1] / re, n - 1)
    r = ResultadoPrueba("Chi-cuadrado para la varianza", f"σ² {SIMBOLO_H0[alt]} {s0_2}", f"σ² {SIMBOLO[alt]} {s0_2}",
                        alfa, chi, "χ²", n - 1, p, crit, ic, "σ²", razon, "Razón s²/σ₀²",
                        "", float(pot), f"(razón σ²/σ₀² = {re:.3f})", alt, distribucion_ref=C,
                        ecuacion=r"\chi^2=\frac{(n-1)s^2}{\sigma_0^2},\quad gl=n-1")
    sw = stats.shapiro(x)[1]
    r.supuestos = [f"Normalidad ESTRICTA — la prueba es muy sensible (Shapiro-Wilk p = {sw:.4f}{' ✓' if sw >= alfa else ' ✗ resultado poco confiable'})",
                   "Observaciones independientes"]
    r.interpretacion = texto_decision(r, f"la varianza poblacional es {SIMBOLO[alt]} {s0_2}",
                                      f"la varianza poblacional es {SIMBOLO[alt]} {s0_2}")
    return r


def z_proporcion(exitos, n, p0, alt="two-sided", alfa=0.05, p_esp=None):
    """Z para una proporción (aproximación normal)."""
    ph = exitos / n
    z = (ph - p0) / np.sqrt(p0 * (1 - p0) / n)
    N = stats.norm(); p = p_desde_dist(N, z, alt)
    met = "wilson"
    if alt == "two-sided":
        ic = proportion_confint(exitos, n, alfa, method=met)
    elif alt == "greater":
        ic = (proportion_confint(exitos, n, 2 * alfa, method=met)[0], 1.0)
    else:
        ic = (0.0, proportion_confint(exitos, n, 2 * alfa, method=met)[1])
    h = proportion_effectsize(ph, p0)
    he = proportion_effectsize(p_esp, p0) if p_esp is not None else h
    pot = NormalIndPower().power(abs(he), nobs1=n, alpha=alfa, ratio=0,
                                 alternative="two-sided" if alt == "two-sided" else "larger")
    r = ResultadoPrueba("Z para una proporción", f"p {SIMBOLO_H0[alt]} {p0}", f"p {SIMBOLO[alt]} {p0}",
                        alfa, z, "Z", None, p, criticos(N, alt, alfa), tuple(ic), "p (Wilson)", h, "h de Cohen",
                        magnitud_d(h), pot, f"(h = {he:.3f})", alt, distribucion_ref=N,
                        ecuacion=r"Z=\frac{\hat p-p_0}{\sqrt{p_0(1-p_0)/n}}")
    ok = n * p0 >= 10 and n * (1 - p0) >= 10
    r.supuestos = [f"np₀ = {n*p0:.1f} y n(1−p₀) = {n*(1-p0):.1f} {'≥ 10 ✓' if ok else '< 10 ✗ — use la binomial exacta'}",
                   "Ensayos independientes de Bernoulli"]
    r.extra["p̂"] = ph
    r.interpretacion = texto_decision(r, f"la proporción poblacional es {SIMBOLO[alt]} {p0}",
                                      f"la proporción poblacional es {SIMBOLO[alt]} {p0}")
    return r


def binomial_exacta(exitos, n, p0, alt="two-sided", alfa=0.05, p_esp=None):
    bt = stats.binomtest(int(exitos), int(n), p0, alternative=alt)
    ic = bt.proportion_ci(confidence_level=1 - alfa, method="exact")
    B = stats.binom(n, p0); ph = exitos / n
    pe = p_esp if p_esp is not None else ph
    # potencia exacta por enumeración de la región de rechazo
    ks = np.arange(n + 1)
    pv = np.array([stats.binomtest(int(k), int(n), p0, alternative=alt).pvalue for k in ks]) if n <= 400 else None
    pot = float(stats.binom.pmf(ks[pv < alfa], n, pe).sum()) if pv is not None else None
    h = proportion_effectsize(ph, p0)
    r = ResultadoPrueba("Binomial exacta", f"p {SIMBOLO_H0[alt]} {p0}", f"p {SIMBOLO[alt]} {p0}", alfa,
                        exitos, "X (n.º de éxitos)", None, bt.pvalue, criticos(B, alt, alfa),
                        (ic.low, ic.high), "p (Clopper-Pearson)", h, "h de Cohen", magnitud_d(h), pot,
                        f"(exacta, p = {pe:.3f})", alt, distribucion_ref=B,
                        ecuacion=r"P(X=k)=\binom{n}{k}p_0^k(1-p_0)^{n-k}")
    r.supuestos = ["Ensayos independientes de Bernoulli con probabilidad constante", "No requiere aproximación normal"]
    r.interpretacion = texto_decision(r, f"la proporción poblacional es {SIMBOLO[alt]} {p0}",
                                      f"la proporción poblacional es {SIMBOLO[alt]} {p0}")
    return r
