"""Módulo 2. Evaluación de supuestos estadísticos y sugerencia de pruebas."""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import normal_ad, acorr_ljungbox
from statsmodels.tsa.stattools import acf


def shapiro_wilk(x):
    w, p = stats.shapiro(x)
    return {"Prueba": "Shapiro-Wilk", "Supuesto": "Normalidad", "Estadístico": w, "Valor-p": p,
            "H₀": "Los datos provienen de una distribución normal"}


def anderson_darling_normal(x):
    a2, p = normal_ad(np.asarray(x, float))   # A² con corrección de Stephens para parámetros estimados
    return {"Prueba": "Anderson-Darling", "Supuesto": "Normalidad", "Estadístico": a2, "Valor-p": p,
            "H₀": "Los datos provienen de una distribución normal"}


def levene(*grupos):
    s, p = stats.levene(*grupos, center="median")  # Brown-Forsythe (robusta)
    return {"Prueba": "Levene (mediana)", "Supuesto": "Homogeneidad de varianzas", "Estadístico": s,
            "Valor-p": p, "H₀": "Todas las varianzas poblacionales son iguales"}


def bartlett(*grupos):
    s, p = stats.bartlett(*grupos)
    return {"Prueba": "Bartlett", "Supuesto": "Homogeneidad de varianzas", "Estadístico": s,
            "Valor-p": p, "H₀": "Todas las varianzas poblacionales son iguales (sensible a no normalidad)"}


def rachas(x):
    """Prueba de rachas de Wald-Wolfowitz alrededor de la mediana."""
    x = np.asarray(x, float)
    med = np.median(x)
    s = x[x != med] > med
    n1, n2 = s.sum(), (~s).sum()
    r = 1 + np.sum(s[1:] != s[:-1])
    mu = 2 * n1 * n2 / (n1 + n2) + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1))
    z = (r - mu) / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return {"Prueba": "Rachas (Wald-Wolfowitz)", "Supuesto": "Aleatoriedad", "Estadístico": z,
            "Valor-p": p, "H₀": "La secuencia es aleatoria",
            "detalle": f"R = {r}, E[R] = {mu:.2f}, n₊ = {n1}, n₋ = {n2}"}


def ljung_box(x, rezagos=None):
    x = np.asarray(x, float)
    h = rezagos or min(10, len(x) // 5)
    lb = acorr_ljungbox(x, lags=[h], return_df=True)
    return {"Prueba": f"Ljung-Box (h = {h})", "Supuesto": "Independencia temporal",
            "Estadístico": float(lb.lb_stat.iloc[0]), "Valor-p": float(lb.lb_pvalue.iloc[0]),
            "H₀": "No hay autocorrelación hasta el rezago h"}


def autocorrelacion(x, rezagos=None):
    x = np.asarray(x, float)
    h = rezagos or min(20, len(x) // 3)
    r = acf(x, nlags=h, fft=False)
    banda = 1.96 / np.sqrt(len(x))
    return pd.DataFrame({"rezago": np.arange(h + 1), "acf": r}), banda


def evaluar(muestras: dict, alfa=0.05, ordenadas_en_tiempo=True):
    """Corre todas las pruebas de supuestos y devuelve una tabla."""
    filas = []
    for nombre, x in muestras.items():
        x = np.asarray(pd.Series(x).dropna(), float)
        if len(x) < 3:
            continue
        pruebas = [shapiro_wilk(x), anderson_darling_normal(x)]
        if len(x) >= 10:
            pruebas.append(rachas(x))
            if ordenadas_en_tiempo:
                pruebas.append(ljung_box(x))
        for d in pruebas:
            d = dict(d)
            d["Muestra"] = nombre
            filas.append(d)
    grupos = [np.asarray(pd.Series(v).dropna(), float) for v in muestras.values()]
    if len(grupos) >= 2:
        for d in (levene(*grupos), bartlett(*grupos)):
            d = dict(d); d["Muestra"] = "Todas"; filas.append(d)
    df = pd.DataFrame(filas)
    if df.empty:
        return df
    df["¿Cumple? (p ≥ α)"] = np.where(df["Valor-p"] >= alfa, "Sí", "No")
    cols = ["Muestra", "Supuesto", "Prueba", "Estadístico", "Valor-p", "¿Cumple? (p ≥ α)", "H₀"]
    return df[cols + [c for c in df.columns if c not in cols]]


def sugerir(tabla: pd.DataFrame, n_muestras: int, pareadas=False, tamanos=None) -> list:
    """Sugiere pruebas según los resultados de los supuestos (no obliga al usuario)."""
    if tabla.empty:
        return ["Datos insuficientes para evaluar supuestos."]
    norm = tabla[tabla.Supuesto == "Normalidad"]
    normal = (norm["¿Cumple? (p ≥ α)"] == "Sí").all()
    homo_t = tabla[tabla.Supuesto == "Homogeneidad de varianzas"]
    homo = (homo_t[homo_t.Prueba.str.startswith("Levene")]["¿Cumple? (p ≥ α)"] == "Sí").all() if len(homo_t) else True
    indep = tabla[tabla.Supuesto.isin(["Aleatoriedad", "Independencia temporal"])]
    indep_ok = (indep["¿Cumple? (p ≥ α)"] == "Sí").all() if len(indep) else True
    s = []
    s.append(f"Normalidad: {'se acepta en todas las muestras' if normal else 'se rechaza en al menos una muestra'}.")
    if n_muestras >= 2:
        s.append(f"Homogeneidad de varianzas (Levene): {'se acepta' if homo else 'se rechaza'}.")
    if not indep_ok:
        s.append("⚠️ Se detectó falta de aleatoriedad o autocorrelación: los valores-p de pruebas que suponen "
                 "independencia pueden ser poco confiables (subestimados con autocorrelación positiva). "
                 "Revise el diseño de muestreo, considere submuestrear o usar métodos de series de tiempo.")
    if n_muestras == 1:
        s.append("Sugerencia (localización): " + ("t de Student para una muestra." if normal else
                 "Wilcoxon de rangos con signo (simetría) o prueba de los signos (mediana)."))
    elif n_muestras == 2 and pareadas:
        s.append("Sugerencia: " + ("t pareada (verificar normalidad de las diferencias)." if normal else
                 "Wilcoxon de rangos con signo sobre las diferencias."))
    elif n_muestras == 2:
        if normal and homo:
            s.append("Sugerencia: t de Student con varianzas iguales (Welch también es válida).")
        elif normal:
            s.append("Sugerencia: t de Welch (varianzas diferentes).")
        else:
            s.append("Sugerencia: Mann-Whitney U (compara distribuciones/localización; "
                     "evalúa medianas solo si las formas son similares).")
    else:
        if normal and homo:
            s.append("Sugerencia: ANOVA de un factor + Tukey HSD.")
        elif normal:
            s.append("Sugerencia: ANOVA de Welch + Games-Howell.")
        else:
            s.append("Sugerencia: Kruskal-Wallis + Dunn (Holm/Bonferroni).")
    if tamanos is not None and min(tamanos) < 15:
        s.append("Nota: hay muestras pequeñas (n < 15); las pruebas de normalidad tienen baja potencia, "
                 "complemente con el gráfico Q-Q.")
    s.append("La independencia de las observaciones debe justificarse también por el diseño de muestreo, "
             "no solo con pruebas estadísticas.")
    return s
