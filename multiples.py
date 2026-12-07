"""Módulo 5. Comparación de múltiples muestras: ANOVA, Welch, Kruskal-Wallis y Friedman."""
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import FTestAnovaPower
from statsmodels.stats.multitest import multipletests

from .resultado import ResultadoPrueba, magnitud_eta, texto_decision


def _limpiar(grupos: dict):
    return {k: np.asarray(pd.Series(v).dropna(), float) for k, v in grupos.items()}


def anova_un_factor(grupos: dict, alfa=0.05, f_esp=None):
    g = _limpiar(grupos); k = len(g); nombres = list(g)
    n = np.array([len(v) for v in g.values()]); N = n.sum()
    medias = np.array([v.mean() for v in g.values()])
    todos = np.concatenate(list(g.values())); mg = todos.mean()
    ssb = (n * (medias - mg) ** 2).sum()
    ssw = sum(((v - v.mean()) ** 2).sum() for v in g.values())
    sst = ((todos - mg) ** 2).sum()
    glb, glw = k - 1, N - k; msb, msw = ssb / glb, ssw / glw
    F = msb / msw; D = stats.f(glb, glw); p = D.sf(F)
    eta2 = ssb / sst; omega2 = max(0.0, (ssb - glb * msw) / (sst + msw))
    f = np.sqrt(eta2 / (1 - eta2)); fe = f_esp if f_esp is not None else f
    pot = FTestAnovaPower().power(effect_size=fe, nobs=N, alpha=alfa, k_groups=k)
    tabla = pd.DataFrame({
        "Fuente": ["Entre grupos", "Dentro de grupos (error)", "Total"],
        "SC": [ssb, ssw, sst], "gl": [glb, glw, N - 1], "CM": [msb, msw, np.nan],
        "F": [F, np.nan, np.nan], "Valor-p": [p, np.nan, np.nan]})
    desc = pd.DataFrame({"Grupo": nombres, "n": n, "Media": medias,
                         "Desv. est.": [v.std(ddof=1) for v in g.values()]})
    tq = stats.t.ppf(1 - alfa / 2, glw)
    desc["IC media LI"] = desc.Media - tq * np.sqrt(msw / n)
    desc["IC media LS"] = desc.Media + tq * np.sqrt(msw / n)
    r = ResultadoPrueba("ANOVA de un factor", "μ₁ = μ₂ = … = μₖ", "Al menos una media es diferente", alfa, F, "F",
                        (glb, glw), p, float(D.ppf(1 - alfa)), efecto=eta2, nombre_efecto="η²",
                        magnitud_efecto=magnitud_eta(eta2), potencia=pot, nota_potencia=f"(f de Cohen = {fe:.3f})",
                        alternativa="greater", distribucion_ref=D,
                        ecuacion=r"F=\frac{SC_{entre}/(k-1)}{SC_{dentro}/(N-k)},\ SC_{entre}=\sum n_j(\bar x_j-\bar x)^2,\ SC_{dentro}=\sum\sum(x_{ij}-\bar x_j)^2")
    r.extra.update({"Tabla ANOVA": tabla, "Medias por grupo": desc, "Media global": mg, "ω²": omega2})
    lev = stats.levene(*g.values(), center="median")[1]
    sw = [stats.shapiro(v)[1] for v in g.values() if len(v) >= 3] or [np.nan]
    r.supuestos = [f"Normalidad por grupo (Shapiro p mínimo = {min(sw):.4f}) {'✓' if min(sw) >= alfa else '✗ (o n < 3)'}",
                   f"Homogeneidad de varianzas (Levene p = {lev:.4f}) {'✓' if lev >= alfa else '✗ — use ANOVA de Welch + Games-Howell'}",
                   "Independencia de observaciones y grupos"]
    r.interpretacion = texto_decision(r, "al menos una media poblacional difiere de las demás",
                                      "existen diferencias entre las medias poblacionales") + f" ω² = {omega2:.3f}."
    return r


def tukey(grupos: dict, alfa=0.05):
    g = _limpiar(grupos); nombres = list(g)
    res = stats.tukey_hsd(*g.values())
    ic = res.confidence_interval(1 - alfa)
    filas = []
    for i, j in itertools.combinations(range(len(g)), 2):
        filas.append({"Grupo A": nombres[i], "Grupo B": nombres[j], "Diferencia (A−B)": res.statistic[i, j],
                      "IC LI": ic.low[i, j], "IC LS": ic.high[i, j], "Valor-p ajustado": res.pvalue[i, j],
                      "Significativo": "Sí" if res.pvalue[i, j] < alfa else "No"})
    return pd.DataFrame(filas)


def anova_welch(grupos: dict, alfa=0.05):
    g = _limpiar(grupos); k = len(g)
    n = np.array([len(v) for v in g.values()]); m = np.array([v.mean() for v in g.values()])
    v = np.array([x.var(ddof=1) for x in g.values()]); w = n / v; W = w.sum()
    mw = (w * m).sum() / W
    A = (w * (m - mw) ** 2).sum() / (k - 1)
    lam = ((1 - w / W) ** 2 / (n - 1)).sum()
    B = 1 + 2 * (k - 2) / (k**2 - 1) * lam
    F = A / B; gl2 = (k**2 - 1) / (3 * lam); D = stats.f(k - 1, gl2); p = D.sf(F)
    r = ResultadoPrueba("ANOVA de Welch (varianzas heterogéneas)", "μ₁ = μ₂ = … = μₖ", "Al menos una media es diferente",
                        alfa, F, "F_W", (k - 1, gl2), p, float(D.ppf(1 - alfa)), alternativa="greater", distribucion_ref=D,
                        ecuacion=r"F_W=\frac{\sum w_j(\bar x_j-\bar x_w)^2/(k-1)}{1+\frac{2(k-2)}{k^2-1}\sum\frac{(1-w_j/W)^2}{n_j-1}},\ w_j=n_j/s_j^2")
    est = (k - 1) * (F - 1) / ((k - 1) * (F - 1) + n.sum())  # ω² aproximado
    r.efecto = max(est, 0); r.nombre_efecto = "ω² aproximado"; r.magnitud_efecto = magnitud_eta(r.efecto)
    r.supuestos = ["Normalidad por grupo", "No requiere varianzas iguales", "Independencia"]
    r.interpretacion = texto_decision(r, "al menos una media poblacional difiere", "existen diferencias entre las medias")
    return r


def games_howell(grupos: dict, alfa=0.05):
    g = _limpiar(grupos); nombres = list(g); k = len(g); filas = []
    for i, j in itertools.combinations(range(k), 2):
        a, b = g[nombres[i]], g[nombres[j]]
        n1, n2 = len(a), len(b); v1, v2 = a.var(ddof=1) / n1, b.var(ddof=1) / n2
        dif = a.mean() - b.mean(); se = np.sqrt(v1 + v2)
        gl = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
        q = abs(dif) / (se / np.sqrt(2))
        p = stats.studentized_range.sf(q, k, gl)
        qc = stats.studentized_range.ppf(1 - alfa, k, gl)
        filas.append({"Grupo A": nombres[i], "Grupo B": nombres[j], "Diferencia (A−B)": dif,
                      "IC LI": dif - qc * se / np.sqrt(2), "IC LS": dif + qc * se / np.sqrt(2),
                      "gl": gl, "Valor-p ajustado": p, "Significativo": "Sí" if p < alfa else "No"})
    return pd.DataFrame(filas)


def kruskal_wallis(grupos: dict, alfa=0.05):
    g = _limpiar(grupos); nombres = list(g); k = len(g)
    todos = np.concatenate(list(g.values())); N = len(todos)
    rk = stats.rankdata(todos); n = np.array([len(v) for v in g.values()])
    cortes = np.cumsum(n)[:-1]; R = np.split(rk, cortes)
    sumas = np.array([r.sum() for r in R]); prom = sumas / n
    H0 = 12 / (N * (N + 1)) * (sumas**2 / n).sum() - 3 * (N + 1)
    _, t = np.unique(todos, return_counts=True)
    C = 1 - (t**3 - t).sum() / (N**3 - N)
    H = H0 / C; D = stats.chi2(k - 1); p = D.sf(H)
    eps2 = H / ((N**2 - 1) / (N + 1))           # ε² de rangos
    eta2H = max(0.0, (H - k + 1) / (N - k))     # η²_H
    r = ResultadoPrueba("Kruskal-Wallis", "Las k distribuciones poblacionales son idénticas",
                        "Al menos una población tiende a valores mayores o menores", alfa, H, "H (corregido por empates)",
                        k - 1, p, float(D.ppf(1 - alfa)), efecto=eps2, nombre_efecto="ε² de rangos",
                        magnitud_efecto=magnitud_eta(eps2), alternativa="greater", distribucion_ref=D,
                        ecuacion=r"H=\frac{\frac{12}{N(N+1)}\sum\frac{R_j^2}{n_j}-3(N+1)}{1-\frac{\sum(t^3-t)}{N^3-N}}")
    r.extra.update({"Rangos por grupo": pd.DataFrame({"Grupo": nombres, "n": n, "Suma de rangos": sumas,
                                                      "Rango promedio": prom, "Mediana": [np.median(v) for v in g.values()]}),
                    "H sin corrección": H0, "Factor de corrección C": C, "η²_H": eta2H})
    r.supuestos = ["Muestras independientes", "Variable ordinal o continua",
                   "Para interpretarla como prueba de medianas, las distribuciones deben tener forma similar"]
    r.interpretacion = texto_decision(r, "al menos una población difiere en localización",
                                      "las poblaciones difieren en localización")
    return r


def dunn(grupos: dict, alfa=0.05, metodo="holm"):
    g = _limpiar(grupos); nombres = list(g)
    todos = np.concatenate(list(g.values())); N = len(todos); rk = stats.rankdata(todos)
    n = np.array([len(v) for v in g.values()]); R = np.split(rk, np.cumsum(n)[:-1])
    prom = np.array([r.mean() for r in R])
    _, t = np.unique(todos, return_counts=True)
    corr = (t**3 - t).sum() / (12 * (N - 1))
    filas = []
    for i, j in itertools.combinations(range(len(g)), 2):
        se = np.sqrt((N * (N + 1) / 12 - corr) * (1 / n[i] + 1 / n[j]))
        z = (prom[i] - prom[j]) / se
        filas.append({"Grupo A": nombres[i], "Grupo B": nombres[j], "Dif. rango promedio": prom[i] - prom[j],
                      "Z": z, "Valor-p": 2 * stats.norm.sf(abs(z))})
    df = pd.DataFrame(filas)
    df["Valor-p ajustado"] = multipletests(df["Valor-p"], method=metodo)[1]
    df["Método"] = metodo.capitalize()
    df["Significativo"] = np.where(df["Valor-p ajustado"] < alfa, "Sí", "No")
    return df


def friedman(tabla: pd.DataFrame, alfa=0.05):
    """tabla: filas = bloques (p. ej., años), columnas = tratamientos (p. ej., trimestres)."""
    X = tabla.dropna().to_numpy(float); b, k = X.shape
    res = stats.friedmanchisquare(*X.T)
    rk = np.apply_along_axis(stats.rankdata, 1, X); Rj = rk.sum(0)
    W = res.statistic / (b * (k - 1))  # W de Kendall
    D = stats.chi2(k - 1)
    r = ResultadoPrueba("Friedman (muestras relacionadas)", "Los k tratamientos tienen la misma distribución dentro de cada bloque",
                        "Al menos un tratamiento tiende a valores mayores o menores", alfa, float(res.statistic), "χ²_F",
                        k - 1, float(res.pvalue), float(D.ppf(1 - alfa)), efecto=W, nombre_efecto="W de Kendall",
                        magnitud_efecto="pequeño" if W < 0.3 else "mediano" if W < 0.5 else "grande",
                        alternativa="greater", distribucion_ref=D,
                        ecuacion=r"\chi^2_F=\frac{12}{bk(k+1)}\sum R_j^2-3b(k+1)")
    r.extra["Rangos"] = pd.DataFrame({"Tratamiento": tabla.columns, "Suma de rangos": Rj, "Rango promedio": Rj / b,
                                      "Mediana": np.median(X, 0)})
    # Post hoc: Wilcoxon pareado con Holm
    filas = []
    for i, j in itertools.combinations(range(k), 2):
        p = stats.wilcoxon(X[:, i], X[:, j]).pvalue
        filas.append({"Grupo A": tabla.columns[i], "Grupo B": tabla.columns[j], "Valor-p": p})
    ph = pd.DataFrame(filas); ph["Valor-p ajustado"] = multipletests(ph["Valor-p"], method="holm")[1]
    ph["Significativo"] = np.where(ph["Valor-p ajustado"] < alfa, "Sí", "No")
    r.extra["Post hoc (Wilcoxon + Holm)"] = ph
    r.extra["bloques"] = b
    r.supuestos = ["Bloques independientes entre sí", "Mediciones dentro del bloque relacionadas", "Variable al menos ordinal"]
    r.interpretacion = texto_decision(r, "al menos un tratamiento difiere dentro de los bloques",
                                      "los tratamientos difieren dentro de los bloques")
    return r


def matriz_pvalores(df_pares: pd.DataFrame, nombres, col="Valor-p ajustado"):
    M = pd.DataFrame(np.ones((len(nombres), len(nombres))), index=nombres, columns=nombres)
    for _, f in df_pares.iterrows():
        M.loc[f["Grupo A"], f["Grupo B"]] = f[col]; M.loc[f["Grupo B"], f["Grupo A"]] = f[col]
    return M
