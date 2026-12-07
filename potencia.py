"""Análisis complementario: potencia, tamaño de muestra y bootstrap."""
import numpy as np
import pandas as pd
from statsmodels.stats.power import TTestPower, TTestIndPower, NormalIndPower, FTestAnovaPower, GofChisquarePower


def tamano_muestra(tipo, efecto, alfa=0.05, potencia=0.8, alternativa="two-sided", k=3, ratio=1.0):
    """Tamaño mínimo de muestra para detectar el efecto especificado.
    tipo: 't1' (una muestra / pareada, d), 't2' (dos muestras independientes, d),
          'prop2' (dos proporciones, h), 'anova' (f de Cohen), 'chi2' (w de Cohen, k celdas)."""
    alt = "two-sided" if alternativa == "two-sided" else "larger"
    if tipo == "t1":
        n = TTestPower().solve_power(abs(efecto), alpha=alfa, power=potencia, alternative=alt)
        return {"n requerido": int(np.ceil(n))}
    if tipo == "t2":
        n = TTestIndPower().solve_power(abs(efecto), alpha=alfa, power=potencia, ratio=ratio, alternative=alt)
        return {"n₁ requerido": int(np.ceil(n)), "n₂ requerido": int(np.ceil(n * ratio))}
    if tipo == "prop2":
        n = NormalIndPower().solve_power(abs(efecto), alpha=alfa, power=potencia, ratio=ratio, alternative=alt)
        return {"n₁ requerido": int(np.ceil(n)), "n₂ requerido": int(np.ceil(n * ratio))}
    if tipo == "anova":
        N = FTestAnovaPower().solve_power(efecto, alpha=alfa, power=potencia, k_groups=k)
        return {"N total requerido": int(np.ceil(N)), "n por grupo": int(np.ceil(N / k))}
    if tipo == "chi2":
        n = GofChisquarePower().solve_power(efecto, alpha=alfa, power=potencia, n_bins=k)
        return {"n requerido": int(np.ceil(n))}
    raise ValueError(tipo)


def curva_potencia(tipo, efecto, alfa=0.05, n_max=200, alternativa="two-sided", k=3):
    ns = np.arange(4, n_max + 1)
    alt = "two-sided" if alternativa == "two-sided" else "larger"
    if tipo == "t1":
        p = TTestPower().power(abs(efecto), ns, alfa, alternative=alt)
    elif tipo == "t2":
        p = TTestIndPower().power(abs(efecto), ns, alfa, alternative=alt)
    elif tipo == "prop2":
        p = NormalIndPower().power(abs(efecto), ns, alfa, alternative=alt)
    elif tipo == "anova":
        ns = np.arange(k * 2, n_max * k + 1, k)
        p = np.array([FTestAnovaPower().power(efecto, n, alfa, k_groups=k) for n in ns])
    else:
        p = np.array([GofChisquarePower().power(efecto, n, alfa, n_bins=k) for n in ns])
    return pd.DataFrame({"n": ns, "Potencia": p})


def bootstrap_diferencia(x, y, func=np.mean, alfa=0.05, B=5000, semilla=7):
    """IC bootstrap percentil para la diferencia de un estadístico entre dos muestras."""
    rng = np.random.default_rng(semilla); x, y = np.asarray(x, float), np.asarray(y, float)
    reps = np.array([func(rng.choice(x, len(x))) - func(rng.choice(y, len(y))) for _ in range(B)])
    return np.percentile(reps, [100 * alfa / 2, 100 * (1 - alfa / 2)]), reps
