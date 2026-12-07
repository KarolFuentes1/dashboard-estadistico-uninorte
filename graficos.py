"""Gráficos interactivos (Plotly) del dashboard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats

PALETA = px.colors.qualitative.Set2


def histograma(muestras: dict):
    fig = go.Figure()
    for i, (k, v) in enumerate(muestras.items()):
        fig.add_trace(go.Histogram(x=v, name=k, opacity=0.65, marker_color=PALETA[i % 8], histnorm="probability density"))
        if len(muestras) == 1:
            xs = np.linspace(np.min(v), np.max(v), 200)
            fig.add_trace(go.Scatter(x=xs, y=stats.gaussian_kde(v)(xs), name="Densidad (KDE)", line=dict(color="black")))
            fig.add_trace(go.Scatter(x=xs, y=stats.norm.pdf(xs, np.mean(v), np.std(v, ddof=1)), name="Normal ajustada",
                                     line=dict(dash="dash", color="firebrick")))
    fig.update_layout(barmode="overlay", title="Histograma", xaxis_title="Valor", yaxis_title="Densidad")
    return fig


def cajas(muestras: dict, puntos=True):
    fig = go.Figure()
    for i, (k, v) in enumerate(muestras.items()):
        fig.add_trace(go.Box(y=v, name=k, boxmean="sd", boxpoints="all" if puntos else "outliers",
                             jitter=0.3, marker_color=PALETA[i % 8]))
    fig.update_layout(title="Diagrama de caja (media ± desviación estándar en línea punteada)", yaxis_title="Valor")
    return fig


def ecdf(muestras: dict):
    fig = go.Figure()
    for i, (k, v) in enumerate(muestras.items()):
        xs = np.sort(v); fig.add_trace(go.Scatter(x=xs, y=np.arange(1, len(xs) + 1) / len(xs), mode="lines",
                                                  line_shape="hv", name=k, line=dict(color=PALETA[i % 8])))
    fig.update_layout(title="Función de distribución acumulada empírica", xaxis_title="Valor", yaxis_title="F(x)")
    return fig


def qq(muestras: dict):
    fig = go.Figure()
    for i, (k, v) in enumerate(muestras.items()):
        (osm, osr), (m, b, r) = stats.probplot(v, dist="norm")
        fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name=k, marker_color=PALETA[i % 8]))
        fig.add_trace(go.Scatter(x=osm, y=m * osm + b, mode="lines", name=f"Recta {k} (R²={r**2:.3f})",
                                 line=dict(color=PALETA[i % 8], dash="dash")))
    fig.update_layout(title="Gráfico Q-Q normal", xaxis_title="Cuantiles teóricos N(0,1)", yaxis_title="Cuantiles muestrales")
    return fig


def serie(x, nombre="Serie"):
    fig = go.Figure(go.Scatter(y=x, mode="lines+markers", name=nombre))
    fig.add_hline(y=np.median(x), line_dash="dot", annotation_text="Mediana")
    fig.update_layout(title="Secuencia de observaciones (orden de registro)", xaxis_title="Índice", yaxis_title="Valor")
    return fig


def acf_plot(df_acf, banda):
    fig = go.Figure(go.Bar(x=df_acf.rezago, y=df_acf.acf, name="ACF"))
    for s in (banda, -banda):
        fig.add_hline(y=s, line_dash="dash", line_color="red")
    fig.update_layout(title="Función de autocorrelación (bandas ±1.96/√n)", xaxis_title="Rezago", yaxis_title="r_k")
    return fig


def region_rechazo(res):
    """Distribución de referencia bajo H0 con región de rechazo, valor crítico y estadístico."""
    D = res.distribucion_ref
    if D is None:
        return None
    discreta = hasattr(D.dist, "pmf")
    est = res.estadistico; alt = res.alternativa; alfa = res.alfa
    lo, hi = D.ppf(0.0005), D.ppf(0.9995)
    lo, hi = min(lo, est), max(hi, est); pad = 0.05 * (hi - lo); lo -= pad; hi += pad
    fig = go.Figure()
    if discreta:
        ks = np.arange(max(int(np.floor(lo)), int(D.support()[0])), int(np.ceil(hi)) + 1)
        pm = D.pmf(ks); crit = res.valor_critico
        if alt == "greater":
            rech = ks >= np.ceil(crit) + (1 if D.sf(np.ceil(crit) - 1) > alfa else 0)
        elif alt == "less":
            rech = ks <= crit - (1 if D.cdf(crit) > alfa else 0)
        else:
            rech = (ks <= crit[0] - (1 if D.cdf(crit[0]) > alfa / 2 else 0)) | (ks >= crit[1] + (1 if D.sf(crit[1] - 1) > alfa / 2 else 0))
        fig.add_trace(go.Bar(x=ks, y=pm, marker_color=np.where(rech, "crimson", "steelblue"), name="P(X=k) bajo H₀"))
        fig.add_vline(x=est, line_color="black", line_width=3, annotation_text=f"Observado = {est:.4g}")
    else:
        xs = np.linspace(lo, hi, 600); ys = D.pdf(xs)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name="Densidad bajo H₀", line=dict(color="steelblue")))
        crit = res.valor_critico
        def sombrear(a, b, color, nombre):
            m = (xs >= a) & (xs <= b)
            if m.sum() < 2:
                return
            fig.add_trace(go.Scatter(x=np.r_[xs[m][0], xs[m], xs[m][-1]], y=np.r_[0, ys[m], 0], fill="toself",
                                     fillcolor=color, line=dict(width=0), name=nombre))
        if alt == "two-sided" and isinstance(crit, tuple):
            sombrear(lo, crit[0], "rgba(220,20,60,0.45)", f"Región de rechazo (α = {alfa})")
            sombrear(crit[1], hi, "rgba(220,20,60,0.45)", "Región de rechazo")
            for c in crit:
                fig.add_vline(x=c, line_dash="dash", line_color="crimson", annotation_text=f"crítico {c:.3f}")
            # área del valor-p
            d0 = abs(est - D.median())
            sombrear(lo, D.median() - d0, "rgba(255,165,0,0.35)", f"Valor-p = {res.valor_p:.4g}")
            sombrear(D.median() + d0, hi, "rgba(255,165,0,0.35)", "Valor-p")
        else:
            c = crit if not isinstance(crit, tuple) else crit[1]
            if alt == "less":
                sombrear(lo, c, "rgba(220,20,60,0.45)", f"Región de rechazo (α = {alfa})")
                sombrear(lo, min(est, hi), "rgba(255,165,0,0.35)", f"Valor-p = {res.valor_p:.4g}")
            else:
                sombrear(c, hi, "rgba(220,20,60,0.45)", f"Región de rechazo (α = {alfa})")
                sombrear(max(est, lo), hi, "rgba(255,165,0,0.35)", f"Valor-p = {res.valor_p:.4g}")
            fig.add_vline(x=c, line_dash="dash", line_color="crimson", annotation_text=f"crítico {c:.3f}")
        fig.add_vline(x=est, line_color="black", line_width=3, annotation_text=f"{res.nombre_estadistico} = {est:.3f}",
                      annotation_position="top left")
    fig.update_layout(title=f"Distribución de referencia bajo H₀ — {res.prueba}", xaxis_title=res.nombre_estadistico,
                      yaxis_title="Densidad / probabilidad", legend=dict(orientation="h", y=-0.2))
    return fig


def medias_ic(desc: pd.DataFrame):
    fig = go.Figure(go.Scatter(x=desc.Grupo, y=desc.Media, mode="markers", marker=dict(size=12),
                               error_y=dict(type="data", symmetric=False, array=desc["IC media LS"] - desc.Media,
                                            arrayminus=desc.Media - desc["IC media LI"]), name="Media ± IC"))
    fig.update_layout(title="Medias por grupo con intervalos de confianza", yaxis_title="Media")
    return fig


def matriz_calor(M: pd.DataFrame, alfa, titulo="Matriz de valores-p ajustados"):
    fig = px.imshow(M, text_auto=".3f", color_continuous_scale=[[0, "crimson"], [alfa, "salmon"], [alfa + 1e-9, "lightgray"], [1, "white"]],
                    zmin=0, zmax=1, aspect="auto")
    fig.update_layout(title=f"{titulo} (rojo: p < {alfa})")
    return fig


def dispersion(x, y, nx="X", ny="Y"):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    fig = go.Figure(go.Scatter(x=x, y=y, mode="markers", name="Observaciones", marker=dict(size=9, color=PALETA[0])))
    if len(x) > 2 and np.ptp(x) > 0:
        b, a = np.polyfit(x, y, 1); xs = np.linspace(x.min(), x.max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=a + b * xs, mode="lines", name=f"y = {a:.4g} + {b:.4g}x", line=dict(color="crimson")))
    fig.update_layout(xaxis_title=nx, yaxis_title=ny)
    fig.update_layout(title=f"Diagrama de dispersión {ny} vs {nx} con recta de mínimos cuadrados")
    return fig


def ajuste_fda(x, modelos: dict, seleccion=None):
    x = np.sort(np.asarray(x, float)); n = len(x)
    Femp = (np.arange(1, n + 1) - 0.44) / (n + 0.12)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Histograma y densidades ajustadas", "FDA empírica (Gringorten) vs teórica"))
    fig.add_trace(go.Histogram(x=x, histnorm="probability density", name="Datos", opacity=0.5, marker_color="gray"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=Femp, mode="markers", name="Empírica", marker_color="black"), 1, 2)
    xs = np.linspace(x.min() - 0.1 * np.ptp(x), x.max() + 0.1 * np.ptp(x), 300)
    for i, (k, d) in enumerate(modelos.items()):
        if seleccion and k not in seleccion:
            continue
        c = PALETA[i % 8]
        fig.add_trace(go.Scatter(x=xs, y=d.pdf(xs), name=k, line=dict(color=c)), 1, 1)
        fig.add_trace(go.Scatter(x=xs, y=d.cdf(xs), name=k, line=dict(color=c), showlegend=False), 1, 2)
    fig.update_layout(height=450)
    return fig


def grafico_retorno(x, modelos: dict, seleccion=None):
    x = np.sort(np.asarray(x, float)); n = len(x)
    Femp = (np.arange(1, n + 1) - 0.44) / (n + 0.12); Temp = 1 / (1 - Femp)
    fig = go.Figure(go.Scatter(x=Temp, y=x, mode="markers", name="Observados (Gringorten)", marker_color="black"))
    T = np.logspace(np.log10(1.01), np.log10(500), 200)
    for i, (k, d) in enumerate(modelos.items()):
        if seleccion and k not in seleccion:
            continue
        fig.add_trace(go.Scatter(x=T, y=d.ppf(1 - 1 / T), name=k, line=dict(color=PALETA[i % 8])))
    fig.update_xaxes(type="log", title="Período de retorno T (años)"); fig.update_yaxes(title="Magnitud")
    fig.update_layout(title="Curva magnitud – período de retorno")
    return fig


def curva_pot(df, objetivo=0.8):
    fig = px.line(df, x="n", y="Potencia"); fig.add_hline(y=objetivo, line_dash="dash")
    fig.update_layout(title="Curva de potencia vs tamaño de muestra"); return fig
