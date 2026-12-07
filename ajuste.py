"""Módulo 7. Pruebas de bondad de ajuste a distribuciones teóricas."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# Distribuciones continuas: nombre -> (objeto scipy, función de ajuste, n.º de parámetros)
CONTINUAS = {
    "Normal": stats.norm,
    "Lognormal": stats.lognorm,
    "Exponencial": stats.expon,
    "Gamma": stats.gamma,
    "Weibull": stats.weibull_min,
    "Gumbel": stats.gumbel_r,
    "GEV": stats.genextreme,
    "Uniforme": stats.uniform,
}
DISCRETAS = ["Binomial", "Poisson", "Binomial negativa"]


def ajustar_continua(nombre, x, metodo="MV"):
    """Estima parámetros por máxima verosimilitud (MV) o momentos (MM).
    Para Lognormal, Gamma y Weibull se fija la localización en 0 (2 parámetros)."""
    d = CONTINUAS[nombre]; x = np.asarray(x, float)
    m, s = x.mean(), x.std(ddof=1)
    if metodo == "MM":
        if nombre == "Normal": return d(m, s), {"μ": m, "σ": s}, 2
        if nombre == "Lognormal":
            sl = np.sqrt(np.log(1 + (s / m) ** 2)); ml = np.log(m) - sl**2 / 2
            return d(sl, 0, np.exp(ml)), {"σ_ln": sl, "μ_ln": ml}, 2
        if nombre == "Exponencial": return d(0, m), {"β (media)": m}, 1
        if nombre == "Gamma":
            a = (m / s) ** 2; return d(a, 0, s**2 / m), {"α (forma)": a, "β (escala)": s**2 / m}, 2
        if nombre == "Gumbel":
            b = s * np.sqrt(6) / np.pi; u = m - 0.5772 * b; return d(u, b), {"u (loc)": u, "α (escala)": b}, 2
        if nombre == "Uniforme":
            a = m - np.sqrt(3) * s; return d(a, 2 * np.sqrt(3) * s), {"a": a, "b": m + np.sqrt(3) * s}, 2
    # Máxima verosimilitud
    if nombre in ("Lognormal", "Gamma", "Weibull"):
        p = d.fit(x, floc=0); dd = d(*p); k = 2
        nombres_p = {"Lognormal": ["σ_ln", "loc", "e^μ_ln"], "Gamma": ["α (forma)", "loc", "β (escala)"],
                     "Weibull": ["k (forma)", "loc", "λ (escala)"]}[nombre]
    elif nombre == "Exponencial":
        p = d.fit(x, floc=0); dd = d(*p); k = 1; nombres_p = ["loc", "β (media)"]
    elif nombre == "Uniforme":
        p = (x.min(), x.max() - x.min()); dd = d(*p); k = 2; nombres_p = ["a", "b − a"]
    else:
        p = d.fit(x); dd = d(*p); k = len(p)
        nombres_p = {"Normal": ["μ", "σ"], "Gumbel": ["u (loc)", "α (escala)"],
                     "GEV": ["c (forma, scipy = −ξ)", "μ (loc)", "σ (escala)"]}[nombre]
    return dd, dict(zip(nombres_p, p)), k


def _estadisticos_edf(x, F):
    """KS (D), Cramér-von Mises (W²) y Anderson-Darling (A²) frente a una FDA F."""
    x = np.sort(x); n = len(x); u = np.clip(F(x), 1e-12, 1 - 1e-12); i = np.arange(1, n + 1)
    D = max((i / n - u).max(), (u - (i - 1) / n).max())
    W2 = 1 / (12 * n) + (((2 * i - 1) / (2 * n) - u) ** 2).sum()
    A2 = -n - ((2 * i - 1) * (np.log(u) + np.log(1 - u[::-1]))).sum() / n
    return D, W2, A2


def chi2_continua(x, dd, k_par, n_clases=None):
    """Chi-cuadrado con clases equiprobables bajo la distribución ajustada."""
    x = np.asarray(x, float); n = len(x)
    m = n_clases or max(5, min(int(np.ceil(1 + 3.322 * np.log10(n))), n // 5))
    bordes = dd.ppf(np.linspace(0, 1, m + 1)); bordes[0], bordes[-1] = -np.inf, np.inf
    O = np.histogram(x, bordes)[0]; E = np.full(m, n / m)
    chi = ((O - E) ** 2 / E).sum(); gl = m - 1 - k_par
    return chi, gl, (stats.chi2.sf(chi, gl) if gl > 0 else np.nan), m


def evaluar_continuas(x, nombres=None, metodo="MV", alfa=0.05, B=199, semilla=42):
    """Ajusta cada distribución, calcula pruebas de bondad de ajuste y criterios de información.
    Los valores-p de KS, CvM y AD se obtienen por bootstrap paramétrico (Monte Carlo), re-estimando
    los parámetros en cada réplica, porque los parámetros se estiman de la misma muestra."""
    x = np.asarray(pd.Series(x).dropna(), float); n = len(x)
    nombres = nombres or list(CONTINUAS)
    rng = np.random.default_rng(semilla); filas = []; modelos = {}
    for nom in nombres:
        if nom in ("Lognormal", "Gamma", "Weibull", "Exponencial") and x.min() <= 0:
            continue
        try:
            dd, par, k = ajustar_continua(nom, x, metodo)
        except Exception:
            continue
        D, W2, A2 = _estadisticos_edf(x, dd.cdf)
        # bootstrap paramétrico
        sim = np.zeros((B, 3))
        for b in range(B):
            xb = dd.rvs(size=n, random_state=rng)
            try:
                db, _, _ = ajustar_continua(nom, xb, metodo)
                sim[b] = _estadisticos_edf(xb, db.cdf)
            except Exception:
                sim[b] = np.nan
        pv = [(np.sum(sim[:, j] >= s) + 1) / (np.sum(~np.isnan(sim[:, j])) + 1) for j, s in enumerate((D, W2, A2))]
        chi, gl, pchi, m = chi2_continua(x, dd, k)
        ll = np.sum(dd.logpdf(x))
        if not np.isfinite(ll):
            ll = -np.inf
        Femp = (np.arange(1, n + 1) - 0.44) / (n + 0.12)  # posición de graficación de Gringorten
        rmse = np.sqrt(np.mean((dd.cdf(np.sort(x)) - Femp) ** 2))
        filas.append({"Distribución": nom, "Parámetros": ", ".join(f"{a}={v:.4g}" for a, v in par.items()), "k": k,
                      "χ²": chi, "gl χ²": gl, "p χ²": pchi, "KS D": D, "p KS": pv[0], "CvM W²": W2, "p CvM": pv[1],
                      "AD A²": A2, "p AD": pv[2], "Log-verosimilitud": ll, "AIC": 2 * k - 2 * ll,
                      "BIC": k * np.log(n) - 2 * ll, "RMSE FDA": rmse})
        modelos[nom] = dd
    df = pd.DataFrame(filas)
    if df.empty:
        return df, modelos
    pc = ["p χ²", "p KS", "p CvM", "p AD"]
    df["Pruebas que NO rechazan"] = (df[pc] >= alfa).sum(1).astype(str) + "/" + df[pc].notna().sum(1).astype(str)
    df["¿Aceptable?"] = np.where((df[["p KS", "p CvM", "p AD"]] >= alfa).all(1), "Sí", "No")
    # Puntaje multicriterio: promedio de rangos en AIC, BIC, RMSE y A² (menor = mejor)
    df["Rango promedio"] = df[["AIC", "BIC", "RMSE FDA", "AD A²"]].rank().mean(1)
    df = df.sort_values(["¿Aceptable?", "Rango promedio"], ascending=[False, True]).reset_index(drop=True)
    return df, modelos


def evaluar_discretas(x, n_ensayos=None, alfa=0.05):
    """Ajuste de Binomial, Poisson y Binomial negativa a conteos (χ² con agrupación de clases)."""
    x = np.asarray(pd.Series(x).dropna(), int); n = len(x); m, v = x.mean(), x.var(ddof=1)
    modelos = {"Poisson": (stats.poisson(m), 1, f"λ={m:.4g}")}
    N = n_ensayos or x.max()
    if N > 0:
        modelos["Binomial"] = (stats.binom(N, m / N), 1, f"N={N}, p={m/N:.4g}")
    if v > m:
        p = m / v; r = m * p / (1 - p)
        modelos["Binomial negativa"] = (stats.nbinom(r, p), 2, f"r={r:.4g}, p={p:.4g} (momentos)")
    filas = []; ks = np.arange(x.min(), x.max() + 1)
    for nom, (dd, k, par) in modelos.items():
        # clases: agrupar colas para que E >= 5
        lim = np.arange(0, x.max() + 2)
        O = np.bincount(x, minlength=len(lim))[: len(lim) - 1].astype(float)
        P = dd.pmf(lim[:-1]); P[-1] += dd.sf(lim[-2])
        E = n * P
        O_, E_ = [], []; ao = ae = 0
        for o, e in zip(O, E):
            ao += o; ae += e
            if ae >= 5:
                O_.append(ao); E_.append(ae); ao = ae = 0
        if ae > 0 and O_:
            O_[-1] += ao; E_[-1] += ae
        O_, E_ = np.array(O_), np.array(E_)
        gl = len(O_) - 1 - k
        chi = ((O_ - E_) ** 2 / E_).sum() if len(O_) > 1 else np.nan
        ll = dd.logpmf(x).sum()
        filas.append({"Distribución": nom, "Parámetros": par, "χ²": chi, "gl": gl,
                      "p χ²": stats.chi2.sf(chi, gl) if gl > 0 else np.nan, "Log-verosimilitud": ll,
                      "AIC": 2 * k - 2 * ll, "BIC": k * np.log(n) - 2 * ll})
    df = pd.DataFrame(filas).sort_values("AIC").reset_index(drop=True)
    df["¿Aceptable?"] = np.where(df["p χ²"] >= alfa, "Sí", "No")
    return df, {k: v[0] for k, v in modelos.items()}, f"Media = {m:.4g}, varianza = {v:.4g} (índice de dispersión = {v/m:.3f})"


def periodos_retorno(dd, T=(2, 5, 10, 25, 50, 100, 500)):
    """Cuantiles de diseño x_T = F⁻¹(1 − 1/T) para series de máximos anuales."""
    T = np.asarray(T, float)
    return pd.DataFrame({"Período de retorno T (años)": T, "Prob. de no excedencia": 1 - 1 / T,
                         "Prob. de excedencia anual": 1 / T, "Cuantil x_T": dd.ppf(1 - 1 / T)})


def prob_valor(dd, valor):
    F = float(dd.cdf(valor))
    return {"P(X ≤ x) no excedencia": F, "P(X > x) excedencia": 1 - F,
            "Período de retorno T = 1/(1−F)": 1 / (1 - F) if F < 1 else np.inf}


def ic_cuantil_bootstrap(x, nombre, T, metodo="MV", alfa=0.05, B=500, semilla=1):
    """IC bootstrap paramétrico del cuantil de diseño."""
    x = np.asarray(x, float); dd, _, _ = ajustar_continua(nombre, x, metodo); rng = np.random.default_rng(semilla)
    q = []
    for _ in range(B):
        xb = dd.rvs(size=len(x), random_state=rng)
        try:
            q.append(ajustar_continua(nombre, xb, metodo)[0].ppf(1 - 1 / T))
        except Exception:
            pass
    q = np.array(q); q = q[np.isfinite(q)]
    return np.percentile(q, [100 * alfa / 2, 100 * (1 - alfa / 2)])
