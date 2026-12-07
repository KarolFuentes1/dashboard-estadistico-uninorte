"""Módulo 1. Estadística descriptiva y análisis exploratorio."""
import numpy as np
import pandas as pd
from scipy import stats


def moda(x):
    vals, cnt = np.unique(x, return_counts=True)
    if cnt.max() == 1:
        return "Sin moda (valores únicos)"
    modas = vals[cnt == cnt.max()]
    return ", ".join(f"{m:.4g}" for m in modas[:5]) + (" ..." if len(modas) > 5 else "")


def resumen(x, alfa=0.05, percentiles=(5, 10, 90, 95)):
    """Calcula los estadísticos descriptivos de una muestra."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    media = x.mean()
    s = x.std(ddof=1) if n > 1 else np.nan
    ee = s / np.sqrt(n) if n > 1 else np.nan
    tcrit = stats.t.ppf(1 - alfa / 2, n - 1) if n > 1 else np.nan
    q1, q2, q3 = np.percentile(x, [25, 50, 75])
    # IC para la varianza (chi-cuadrado)
    if n > 1:
        var_li = (n - 1) * s**2 / stats.chi2.ppf(1 - alfa / 2, n - 1)
        var_ls = (n - 1) * s**2 / stats.chi2.ppf(alfa / 2, n - 1)
    else:
        var_li = var_ls = np.nan
    d = {
        "n": n,
        "Media": media,
        "Mediana": q2,
        "Moda": moda(x),
        "Varianza": s**2,
        "Desviación estándar": s,
        "Coef. de variación (%)": 100 * s / media if media != 0 else np.nan,
        "Mínimo": x.min(),
        "Q1 (P25)": q1,
        "Q3 (P75)": q3,
        "Máximo": x.max(),
        "Rango": x.max() - x.min(),
        "Rango intercuartílico": q3 - q1,
    }
    for p in percentiles:
        d[f"P{p}"] = np.percentile(x, p)
    d.update({
        "Asimetría (g1)": stats.skew(x, bias=False) if n > 2 else np.nan,
        "Exceso de curtosis (g2)": stats.kurtosis(x, bias=False) if n > 3 else np.nan,
        "Error estándar de la media": ee,
        f"IC {100*(1-alfa):.0f}% media - LI": media - tcrit * ee,
        f"IC {100*(1-alfa):.0f}% media - LS": media + tcrit * ee,
        f"IC {100*(1-alfa):.0f}% varianza - LI": var_li,
        f"IC {100*(1-alfa):.0f}% varianza - LS": var_ls,
    })
    return d


def tabla_resumen(muestras: dict, alfa=0.05):
    """Tabla de estadísticos para varias muestras (columnas)."""
    return pd.DataFrame({k: resumen(v, alfa) for k, v in muestras.items()})


def atipicos(x, k_iqr=1.5, z_lim=3.0):
    """Identifica valores atípicos por IQR (Tukey) y por Z-score."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    li, ls = q1 - k_iqr * iqr, q3 + k_iqr * iqr
    z = (x - x.mean()) / x.std(ddof=1)
    df = pd.DataFrame({"posición": np.arange(1, len(x) + 1), "valor": x, "z": z})
    df["atípico_IQR"] = (x < li) | (x > ls)
    df["atípico_Z"] = np.abs(z) > z_lim
    return df[df.atípico_IQR | df.atípico_Z].reset_index(drop=True), (li, ls)


def ic_bootstrap(x, func=np.mean, alfa=0.05, B=2000, semilla=123):
    """Intervalo de confianza bootstrap (percentil y BCa) para un estadístico."""
    x = np.asarray(x, dtype=float)
    r = stats.bootstrap((x,), func, confidence_level=1 - alfa, n_resamples=B,
                        method="BCa", random_state=semilla)
    rng = np.random.default_rng(semilla)
    reps = np.array([func(rng.choice(x, len(x), replace=True)) for _ in range(B)])
    perc = np.percentile(reps, [100 * alfa / 2, 100 * (1 - alfa / 2)])
    return {"BCa": (r.confidence_interval.low, r.confidence_interval.high),
            "Percentil": tuple(perc), "réplicas": reps}
