"""Módulo 4. Pruebas de hipótesis para dos muestras."""
import numpy as np
from scipy import stats
from statsmodels.stats.power import TTestIndPower, TTestPower, NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize, confint_proportions_2indep
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar

from .resultado import (ResultadoPrueba, SIMBOLO, SIMBOLO_H0, criticos, p_desde_dist,
                        magnitud_d, magnitud_r, texto_decision)

ALTP = lambda a: "two-sided" if a == "two-sided" else "larger"


def _ic(est, ee, dist, alt, alfa):
    if alt == "two-sided":
        q = dist.ppf(1 - alfa / 2); return (est - q * ee, est + q * ee)
    q = dist.ppf(1 - alfa)
    return (est - q * ee, np.inf) if alt == "greater" else (-np.inf, est + q * ee)


def _norm_txt(x, y, alfa):
    p1, p2 = stats.shapiro(x)[1], stats.shapiro(y)[1]
    ok = p1 >= alfa and p2 >= alfa
    return f"Normalidad en ambas muestras (Shapiro p = {p1:.4f}, {p2:.4f}) {'✓' if ok else '✗'}"


def t_independiente(x, y, delta0=0.0, alt="two-sided", alfa=0.05, varianzas_iguales=True, d_esp=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y); m1, m2 = x.mean(), y.mean(); v1, v2 = x.var(ddof=1), y.var(ddof=1)
    if varianzas_iguales:
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
        ee = np.sqrt(sp2 * (1 / n1 + 1 / n2)); gl = n1 + n2 - 2
        nombre = "t de Student (dos muestras independientes, varianzas iguales)"
        ec = r"t=\frac{(\bar x_1-\bar x_2)-\Delta_0}{s_p\sqrt{1/n_1+1/n_2}},\ s_p^2=\frac{(n_1-1)s_1^2+(n_2-1)s_2^2}{n_1+n_2-2}"
    else:
        ee = np.sqrt(v1 / n1 + v2 / n2)
        gl = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        nombre = "t de Welch (varianzas diferentes)"
        ec = r"t=\frac{(\bar x_1-\bar x_2)-\Delta_0}{\sqrt{s_1^2/n_1+s_2^2/n_2}},\ \nu=\frac{(s_1^2/n_1+s_2^2/n_2)^2}{\frac{(s_1^2/n_1)^2}{n_1-1}+\frac{(s_2^2/n_2)^2}{n_2-1}}"
    t = (m1 - m2 - delta0) / ee
    T = stats.t(gl); p = p_desde_dist(T, t, alt)
    sp = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    d = (m1 - m2 - delta0) / sp
    g = d * (1 - 3 / (4 * (n1 + n2) - 9))  # corrección de Hedges
    de = d_esp if d_esp is not None else d
    pot = TTestIndPower().power(abs(de), nobs1=n1, ratio=n2 / n1, alpha=alfa, alternative=ALTP(alt))
    r = ResultadoPrueba(nombre, f"μ₁ − μ₂ {SIMBOLO_H0[alt]} {delta0}", f"μ₁ − μ₂ {SIMBOLO[alt]} {delta0}",
                        alfa, t, "t", gl, p, criticos(T, alt, alfa), _ic(m1 - m2, ee, T, alt, alfa), "μ₁ − μ₂",
                        g, "g de Hedges", magnitud_d(g), pot, f"(d = {de:.3f})", alt, distribucion_ref=T, ecuacion=ec)
    lev = stats.levene(x, y, center="median")[1]
    r.supuestos = [_norm_txt(x, y, alfa), "Muestras independientes entre sí y dentro de sí",
                   f"Homogeneidad de varianzas (Levene p = {lev:.4f}) " +
                   (("✓" if lev >= alfa else "✗ — use Welch") if varianzas_iguales else "(no requerida en Welch)")]
    r.extra.update({"Media 1": m1, "Media 2": m2, "s₁": np.sqrt(v1), "s₂": np.sqrt(v2), "n₁": n1, "n₂": n2})
    r.interpretacion = texto_decision(r, f"la diferencia de medias μ₁ − μ₂ es {SIMBOLO[alt]} {delta0}",
                                      f"la diferencia de medias μ₁ − μ₂ es {SIMBOLO[alt]} {delta0}")
    return r


def mann_whitney(x, y, alt="two-sided", alfa=0.05, d_esp=None):
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    res = stats.mannwhitneyu(x, y, alternative=alt, method="auto")
    U = res.statistic
    rk = stats.rankdata(np.concatenate([x, y])); N = n1 + n2
    _, t = np.unique(np.concatenate([x, y]), return_counts=True)
    mu = n1 * n2 / 2
    var = n1 * n2 / 12 * ((N + 1) - (t**3 - t).sum() / (N * (N - 1)))
    z = (U - mu) / np.sqrt(var)
    rbc = 2 * U / (n1 * n2) - 1   # correlación biserial de rangos
    ps = U / (n1 * n2)            # probabilidad de superioridad P(X>Y)
    # IC Hodges-Lehmann de la diferencia de localización
    dif = np.sort((x[:, None] - y[None, :]).ravel())
    za = stats.norm.ppf(1 - alfa / 2)
    k = int(np.floor(mu - za * np.sqrt(n1 * n2 * (N + 1) / 12)))
    ic = (dif[k], dif[-k - 1]) if 0 <= k < len(dif) // 2 else None
    sp = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (N - 2))
    de = d_esp if d_esp is not None else (x.mean() - y.mean()) / sp
    pot = TTestIndPower().power(abs(de), nobs1=n1 * 3 / np.pi, ratio=n2 / n1, alpha=alfa, alternative=ALTP(alt))
    Nn = stats.norm()
    r = ResultadoPrueba("Mann-Whitney U (Wilcoxon de suma de rangos)",
                        "Las dos distribuciones son iguales (P(X>Y) = 0.5)",
                        {"two-sided": "P(X>Y) ≠ 0.5 (diferencia de localización)", "greater": "X tiende a ser mayor que Y",
                         "less": "X tiende a ser menor que Y"}[alt],
                        alfa, z, "Z (U estandarizado)", None, res.pvalue, criticos(Nn, alt, alfa), ic,
                        "Desplazamiento de localización (Hodges-Lehmann)", rbc, "r biserial de rangos", magnitud_r(rbc),
                        pot, "(aprox. ERA = 3/π)", alt, distribucion_ref=Nn,
                        ecuacion=r"U_1=R_1-\frac{n_1(n_1+1)}{2},\quad Z=\frac{U-n_1n_2/2}{\sqrt{\frac{n_1n_2}{12}\left[(N+1)-\frac{\sum(t^3-t)}{N(N-1)}\right]}}")
    r.extra.update({"U": U, "Mediana 1": np.median(x), "Mediana 2": np.median(y), "P(X>Y)": ps,
                    "Suma de rangos 1": rk[:n1].sum(), "Suma de rangos 2": rk[n1:].sum()})
    r.supuestos = ["Muestras independientes", "Variable ordinal o continua",
                   "Compara medianas SOLO si ambas distribuciones tienen la misma forma; en general evalúa P(X>Y)"]
    r.interpretacion = texto_decision(r, "las dos poblaciones difieren en localización (una tiende a valores mayores)",
                                      "las dos poblaciones difieren en localización")
    return r


def t_pareada(x, y, delta0=0.0, alt="two-sided", alfa=0.05, d_esp=None):
    x, y = np.asarray(x, float), np.asarray(y, float); d = x - y; n = len(d)
    db, sd = d.mean(), d.std(ddof=1); ee = sd / np.sqrt(n); t = (db - delta0) / ee
    T = stats.t(n - 1); p = p_desde_dist(T, t, alt)
    dz = (db - delta0) / sd; de = d_esp if d_esp is not None else dz
    pot = TTestPower().power(abs(de), nobs=n, alpha=alfa, alternative=ALTP(alt))
    r = ResultadoPrueba("t de Student pareada", f"μ_d {SIMBOLO_H0[alt]} {delta0}", f"μ_d {SIMBOLO[alt]} {delta0}",
                        alfa, t, "t", n - 1, p, criticos(T, alt, alfa), _ic(db, ee, T, alt, alfa), "μ_d = μ₁ − μ₂",
                        dz, "d_z de Cohen", magnitud_d(dz), pot, f"(d_z = {de:.3f})", alt, distribucion_ref=T,
                        ecuacion=r"t=\frac{\bar d-\Delta_0}{s_d/\sqrt{n}},\quad d_i=x_{1i}-x_{2i},\ gl=n-1")
    sw = stats.shapiro(d)[1]
    r.supuestos = [f"Normalidad de las diferencias (Shapiro p = {sw:.4f}) {'✓' if sw >= alfa else '✗ — use Wilcoxon'}",
                   "Pares independientes entre sí", "Emparejamiento natural (mismo año, sitio, unidad)"]
    r.extra.update({"Media de diferencias": db, "s_d": sd, "r(x,y)": np.corrcoef(x, y)[0, 1]})
    r.interpretacion = texto_decision(r, f"la media de las diferencias es {SIMBOLO[alt]} {delta0}",
                                      f"la media de las diferencias es {SIMBOLO[alt]} {delta0}")
    return r


def wilcoxon_pareada(x, y, alt="two-sided", alfa=0.05, d_esp=None):
    from .una_muestra import wilcoxon_una
    d = np.asarray(x, float) - np.asarray(y, float)
    r = wilcoxon_una(d, 0.0, alt, alfa, d_esp)
    r.prueba = "Wilcoxon de rangos con signo (muestras pareadas)"
    r.h0 = "La distribución de las diferencias es simétrica alrededor de 0"
    r.h1 = f"Pseudomediana de las diferencias {SIMBOLO[alt]} 0"
    r.ic_parametro = "Pseudomediana de d (Hodges-Lehmann)"
    r.supuestos = ["Diferencias con distribución simétrica", "Pares independientes"]
    r.interpretacion = texto_decision(r, f"las diferencias pareadas tienen localización {SIMBOLO[alt]} 0",
                                      f"las diferencias pareadas tienen localización {SIMBOLO[alt]} 0")
    return r


def f_varianzas(x, y, alt="two-sided", alfa=0.05, razon_esp=None):
    x, y = np.asarray(x, float), np.asarray(y, float); n1, n2 = len(x), len(y)
    v1, v2 = x.var(ddof=1), y.var(ddof=1); F = v1 / v2
    D = stats.f(n1 - 1, n2 - 1); p = p_desde_dist(D, F, alt, simetrica=False)
    if alt == "two-sided":
        ic = (F / D.ppf(1 - alfa / 2), F / D.ppf(alfa / 2))
    elif alt == "greater":
        ic = (F / D.ppf(1 - alfa), np.inf)
    else:
        ic = (0, F / D.ppf(alfa))
    crit = criticos(D, alt, alfa); re = razon_esp if razon_esp is not None else F
    if alt == "greater":
        pot = stats.f.sf(crit / re, n1 - 1, n2 - 1)
    elif alt == "less":
        pot = stats.f.cdf(crit / re, n1 - 1, n2 - 1)
    else:
        pot = stats.f.cdf(crit[0] / re, n1 - 1, n2 - 1) + stats.f.sf(crit[1] / re, n1 - 1, n2 - 1)
    r = ResultadoPrueba("F para razón de varianzas", f"σ₁²/σ₂² {SIMBOLO_H0[alt]} 1", f"σ₁²/σ₂² {SIMBOLO[alt]} 1",
                        alfa, F, "F", (n1 - 1, n2 - 1), p, crit, ic, "σ₁²/σ₂²", F, "Razón s₁²/s₂²", "", float(pot),
                        f"(razón = {re:.3f})", alt, distribucion_ref=D,
                        ecuacion=r"F=\frac{s_1^2}{s_2^2},\quad gl=(n_1-1,\ n_2-1)")
    r.supuestos = [_norm_txt(x, y, alfa) + " — la prueba F es MUY sensible a la no normalidad", "Muestras independientes"]
    r.interpretacion = texto_decision(r, f"la razón de varianzas es {SIMBOLO[alt]} 1", f"la razón de varianzas es {SIMBOLO[alt]} 1")
    return r


def fligner(*grupos, alfa=0.05):
    s, p = stats.fligner(*grupos)
    k = len(grupos); C = stats.chi2(k - 1)
    r = ResultadoPrueba("Fligner-Killeen", "Las varianzas (dispersiones) son iguales",
                        "Al menos una dispersión es diferente", alfa, s, "χ² (FK)", k - 1, p,
                        float(C.ppf(1 - alfa)), alternativa="greater", distribucion_ref=C,
                        ecuacion=r"FK=\frac{\sum n_j(\bar a_j-\bar a)^2}{s_a^2}\sim\chi^2_{k-1}")
    r.supuestos = ["Muestras independientes", "No requiere normalidad (robusta)"]
    r.interpretacion = texto_decision(r, "las dispersiones poblacionales difieren", "las dispersiones poblacionales difieren")
    return r


def z_dos_proporciones(x1, n1, x2, n2, alt="two-sided", alfa=0.05):
    p1, p2 = x1 / n1, x2 / n2; pc = (x1 + x2) / (n1 + n2)
    z = (p1 - p2) / np.sqrt(pc * (1 - pc) * (1 / n1 + 1 / n2))
    N = stats.norm(); p = p_desde_dist(N, z, alt)
    ic = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb", alpha=alfa)
    h = proportion_effectsize(p1, p2)
    pot = NormalIndPower().power(abs(h), nobs1=n1, ratio=n2 / n1, alpha=alfa, alternative=ALTP(alt))
    r = ResultadoPrueba("Z para dos proporciones independientes", f"p₁ {SIMBOLO_H0[alt]} p₂", f"p₁ {SIMBOLO[alt]} p₂",
                        alfa, z, "Z", None, p, criticos(N, alt, alfa), tuple(ic), "p₁ − p₂ (Newcombe)", h, "h de Cohen",
                        magnitud_d(h), pot, f"(h = {h:.3f})", alt, distribucion_ref=N,
                        ecuacion=r"Z=\frac{\hat p_1-\hat p_2}{\sqrt{\bar p(1-\bar p)(1/n_1+1/n_2)}}")
    ok = min(x1, n1 - x1, x2, n2 - x2) >= 5
    r.supuestos = [f"Conteos de éxitos y fracasos ≥ 5 en cada grupo {'✓' if ok else '✗ — use Fisher exacta'}", "Muestras independientes"]
    r.extra.update({"p̂₁": p1, "p̂₂": p2})
    r.interpretacion = texto_decision(r, f"p₁ {SIMBOLO[alt]} p₂", f"p₁ {SIMBOLO[alt]} p₂")
    return r


def fisher_exacta(tabla, alt="two-sided", alfa=0.05):
    tabla = np.asarray(tabla)
    res = stats.fisher_exact(tabla, alternative=alt)
    a, b, c, d = tabla.ravel() + 0.5 * (tabla.min() == 0)
    OR = a * d / (b * c); se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d); z = stats.norm.ppf(1 - alfa / 2)
    r = ResultadoPrueba("Prueba exacta de Fisher (2×2)", "OR = 1 (independencia / p₁ = p₂)", f"OR {SIMBOLO[alt]} 1",
                        alfa, float(res.statistic), "OR muestral", None, float(res.pvalue), None,
                        (OR * np.exp(-z * se), OR * np.exp(z * se)), "Odds ratio (Woolf)", OR, "Odds ratio", "",
                        alternativa=alt, ecuacion=r"P=\frac{\binom{a+b}{a}\binom{c+d}{c}}{\binom{n}{a+c}}")
    r.supuestos = ["Totales marginales considerados fijos", "Observaciones independientes", "Válida con conteos pequeños"]
    r.interpretacion = texto_decision(r, "existe asociación entre las dos variables (las proporciones difieren)",
                                      "existe asociación entre las dos variables")
    return r


def mcnemar(tabla, alfa=0.05):
    tabla = np.asarray(tabla); b, c = tabla[0, 1], tabla[1, 0]
    exacta = (b + c) < 25
    res = sm_mcnemar(tabla, exact=exacta, correction=True)
    C = stats.chi2(1)
    r = ResultadoPrueba("McNemar (proporciones pareadas)", "p₁ = p₂ (b = c, homogeneidad marginal)", "p₁ ≠ p₂",
                        alfa, float(res.statistic), "χ² (con corrección)" if not exacta else "min(b,c) (binomial exacta)",
                        None if exacta else 1, float(res.pvalue), None if exacta else float(C.ppf(1 - alfa)),
                        efecto=b / c if c > 0 else np.inf, nombre_efecto="OR pareado b/c", alternativa="two-sided",
                        distribucion_ref=None if exacta else C,
                        ecuacion=r"\chi^2=\frac{(|b-c|-1)^2}{b+c}")
    r.supuestos = ["Datos pareados dicotómicos", "Pares independientes", "Solo los pares discordantes aportan información"]
    r.interpretacion = texto_decision(r, "las proporciones marginales pareadas difieren", "las proporciones marginales pareadas difieren")
    return r


def ks_dos(x, y, alt="two-sided", alfa=0.05):
    res = stats.ks_2samp(x, y, alternative=alt)
    n1, n2 = len(x), len(y)
    c = np.sqrt(-np.log(alfa / 2) * 0.5) * np.sqrt((n1 + n2) / (n1 * n2))
    r = ResultadoPrueba("Kolmogorov-Smirnov de dos muestras", "F₁(x) = F₂(x) para todo x",
                        {"two-sided": "F₁ ≠ F₂", "greater": "F₁(x) > F₂(x) para algún x", "less": "F₁(x) < F₂(x) para algún x"}[alt],
                        alfa, float(res.statistic), "D", None, float(res.pvalue), float(c), alternativa=alt,
                        efecto=float(res.statistic), nombre_efecto="D (distancia máxima entre FDA)",
                        ecuacion=r"D=\sup_x|F_{1,n_1}(x)-F_{2,n_2}(x)|")
    r.supuestos = ["Muestras independientes", "Variable continua", "Sensible a cualquier diferencia (localización, escala o forma)"]
    r.interpretacion = texto_decision(r, "las dos muestras provienen de distribuciones diferentes",
                                      "las dos muestras provienen de distribuciones diferentes")
    return r
