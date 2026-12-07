"""
Dashboard interactivo de análisis estadístico y pruebas de hipótesis
Universidad del Norte — Doctorado en Ingeniería Civil
Asignatura: Diseño y Análisis Estadístico — Prof. Humberto Ávila
Autora: Karol Lucía Fuentes Escobar

Ejecución:  streamlit run app.py
"""
import io
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import sys

# Funciona tanto con la estructura de carpetas (motor/, datos/, assets/)
# como con todos los archivos sueltos en la misma carpeta.
RAIZ = Path(__file__).resolve().parent
for _ruta in (RAIZ / "motor", RAIZ):
    if _ruta.exists() and str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))
import descriptiva as de, supuestos as su, una_muestra as um, dos_muestras as dm  # noqa: E402
import multiples as mu, categoricas as ca, ajuste as aj, correlacion as co  # noqa: E402
import potencia as po, graficos as gr  # noqa: E402
from resultado import NOMBRE_ALT  # noqa: E402

DATOS = RAIZ / "datos" if (RAIZ / "datos").exists() else RAIZ
st.set_page_config(page_title="Dashboard Estadístico – Caudales", page_icon="📊", layout="wide")

# ---------------------------------------------------------------------------
# Estado de la sesión: resultados acumulados para exportar
# ---------------------------------------------------------------------------
if "historial" not in st.session_state:
    st.session_state.historial = []   # lista de (módulo, ResultadoPrueba o DataFrame, título)


@st.cache_data(show_spinner=False)
def ajuste_cacheado(x_tuple, dists, metodo, alfa, B):
    tabla, modelos = aj.evaluar_continuas(np.array(x_tuple), list(dists), metodo, alfa, B)
    return tabla, modelos


def guardar(modulo, objeto, titulo):
    st.session_state.historial.append((modulo, objeto, titulo, dt.datetime.now().strftime("%H:%M:%S")))


# ---------------------------------------------------------------------------
# Presentación de un resultado de prueba
# ---------------------------------------------------------------------------
def mostrar_resultado(res, modulo="", graficar=True, clave=""):
    st.markdown(f"#### {res.prueba}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Estadístico {res.nombre_estadistico}", f"{res.estadistico:.4g}")
    c2.metric("Valor-p", f"{res.valor_p:.4g}" if res.valor_p >= 1e-4 else f"{res.valor_p:.2e}")
    c3.metric("α", res.alfa)
    c4.metric("Decisión", "Rechazar H₀" if res.rechaza else "No rechazar H₀")
    if res.ecuacion:
        st.latex(res.ecuacion)
    izq, der = st.columns([1, 1])
    with izq:
        d = res.como_dict()
        tabla = pd.DataFrame({"Resultado": list(d.keys()), "Valor": [str(v) for v in d.values()]})
        st.dataframe(tabla, hide_index=True, width="stretch", height=520)
    with der:
        if graficar:
            fig = gr.region_rechazo(res)
            if fig is not None:
                st.plotly_chart(fig, width="stretch", key=f"rr_{clave}_{res.prueba}")
            else:
                st.info("Esta prueba no tiene una distribución de referencia continua única para graficar "
                        "(estadístico exacto o de permutación).")
    (st.error if res.rechaza else st.success)("**Conclusión:** " + res.interpretacion)
    with st.expander("Supuestos y limitaciones"):
        for s in res.supuestos:
            st.markdown(f"- {s}")
    for k, v in res.extra.items():
        if isinstance(v, pd.DataFrame):
            with st.expander(k):
                st.dataframe(v.round(5) if hasattr(v, "round") else v, width="stretch")
    if st.button("➕ Agregar al informe exportable", key=f"add_{clave}_{res.prueba}"):
        guardar(modulo, res, res.prueba)
        st.toast("Resultado agregado al informe")


def selector_alternativa(clave):
    alt = st.radio("Hipótesis alternativa", ["two-sided", "greater", "less"], format_func=lambda a: {
        "two-sided": "Bilateral (≠)", "greater": "Unilateral superior (>)", "less": "Unilateral inferior (<)"}[a],
        horizontal=True, key=clave)
    return alt


def efecto_especificado(clave, etiqueta="Tamaño de efecto para la potencia (d de Cohen)", defecto=0.5):
    usar = st.checkbox("Calcular potencia para un efecto especificado (si no, usa el efecto observado)", key=f"u{clave}")
    return st.number_input(etiqueta, value=defecto, step=0.05, key=clave) if usar else None


# ---------------------------------------------------------------------------
# Barra lateral: configuración
# ---------------------------------------------------------------------------
with st.sidebar:
    logo = next((p for p in (RAIZ / "assets" / "logo_uninorte.png", RAIZ / "logo_uninorte.png") if p.exists()), RAIZ / "x.png")
    if logo.exists():
        st.image(str(logo), width="stretch")
    st.markdown("### ⚙️ Panel de configuración")
    fuente = st.selectbox("Fuente de datos", ["Bases de ejemplo (caudales)", "Importar CSV / Excel",
                                              "Pegar tabla (desde Excel)", "Ingreso manual"])
    df = None
    if fuente == "Bases de ejemplo (caudales)":
        archivos = sorted(p.name for p in DATOS.glob("*.csv"))
        sel = st.selectbox("Base de datos", archivos)
        df = pd.read_csv(DATOS / sel)
    elif fuente == "Importar CSV / Excel":
        up = st.file_uploader("Archivo", type=["csv", "xlsx", "xls", "txt"])
        if up is not None:
            if up.name.lower().endswith((".xlsx", ".xls")):
                xl = pd.ExcelFile(up); hoja = st.selectbox("Hoja", xl.sheet_names); df = xl.parse(hoja)
            else:
                sep = st.selectbox("Separador", [",", ";", "\t"], format_func=lambda s: {"\t": "Tabulador"}.get(s, s))
                dec = st.selectbox("Decimal", [".", ","])
                df = pd.read_csv(up, sep=sep, decimal=dec)
    elif fuente == "Pegar tabla (desde Excel)":
        txt = st.text_area("Pegue aquí (con encabezados, separado por tabuladores)", height=180,
                           value="A\tB\n12.1\t14.3\n11.8\t15.0\n13.4\t13.9\n12.7\t16.2\n12.0\t15.1")
        dec = st.selectbox("Separador decimal", [".", ","], key="decp")
        try:
            df = pd.read_csv(io.StringIO(txt), sep="\t", decimal=dec)
        except Exception as e:
            st.error(f"No se pudo leer la tabla: {e}")
    else:
        st.caption("Escriba los valores de cada muestra separados por comas o espacios.")
        k = st.number_input("Número de muestras", 1, 8, 2)
        cols = {}
        for i in range(int(k)):
            t = st.text_input(f"Muestra {i+1}", value="", key=f"man{i}")
            v = pd.to_numeric(pd.Series(t.replace(";", ",").replace(" ", ",").split(",")), errors="coerce").dropna()
            if len(v):
                cols[f"Muestra_{i+1}"] = v.reset_index(drop=True)
        if cols:
            df = pd.DataFrame(cols)
        else:
            st.info("Ingrese datos para continuar.")

    alfa = st.select_slider("Nivel de significancia α", options=[0.001, 0.01, 0.025, 0.05, 0.10], value=0.05)
    modulo = st.radio("Módulo", ["1. Descriptiva y exploratoria", "2. Supuestos", "3. Una muestra",
                                 "4. Dos muestras", "5. Múltiples muestras", "6. Proporciones y categóricos",
                                 "7. Bondad de ajuste", "8. Correlación", "9. Potencia y tamaño de muestra",
                                 "10. Exportar resultados"])
    st.caption(f"Resultados en el informe: {len(st.session_state.historial)}")

st.title("📊 Dashboard de análisis estadístico y pruebas de hipótesis")
st.caption("Aplicación a series hidrológicas (caudales y niveles) · Universidad del Norte · Diseño y Análisis Estadístico")

if df is None:
    st.warning("Cargue o ingrese datos en el panel izquierdo.")
    st.stop()

num_cols = df.select_dtypes("number").columns.tolist()
UTILES = [c for c in num_cols if c.lower() not in ("anio", "año", "year", "mes", "fecha", "rownames") and df[c].nunique() > 2] or num_cols
cat_cols = [c for c in df.columns if df[c].nunique() <= 12 or (c not in num_cols and df[c].nunique() < len(df))]

with st.expander(f"👁️ Vista de datos ({df.shape[0]} filas × {df.shape[1]} columnas)", expanded=False):
    st.dataframe(df, width="stretch")


def elegir_muestras(clave, minimo=1, maximo=None, permitir_largo=True):
    """Devuelve un diccionario {nombre: array}. Formato ancho (columnas) o largo (valor + grupo)."""
    formato = "Columnas (formato ancho)"
    utiles = [c for c in num_cols if c.lower() not in ("anio", "año", "year", "mes", "fecha")] or num_cols
    if permitir_largo and cat_cols:
        hay_texto = any(c not in num_cols and 2 <= df[c].nunique() <= 12 for c in cat_cols)
        largo_defecto = 1 if (minimo >= 2 and (len(utiles) < minimo or hay_texto)) else 0
        formato = st.radio("Estructura de las muestras", ["Columnas (formato ancho)", "Valor + grupo (formato largo)"],
                           horizontal=True, key=f"f{clave}", index=largo_defecto)
    if formato.startswith("Columnas"):
        defecto = utiles[:max(minimo, 1)] if minimo > 1 else utiles[:1]
        sel = st.multiselect("Variables (cada columna es una muestra)", num_cols,
                             default=defecto[:maximo] if maximo else defecto, key=f"s{clave}",
                             max_selections=maximo)
        return {c: df[c].dropna().to_numpy(float) for c in sel}
    v = st.selectbox("Variable de respuesta", num_cols, index=num_cols.index(utiles[0]), key=f"v{clave}")
    opciones_g = [c for c in cat_cols if c != v]
    texto_g = sorted([c for c in opciones_g if c not in num_cols and 2 <= df[c].nunique() <= 12],
                     key=lambda c: df[c].nunique())
    g = st.selectbox("Variable de agrupación", opciones_g,
                     index=opciones_g.index(texto_g[0]) if texto_g else 0, key=f"g{clave}")
    niveles = sorted(df[g].dropna().unique().tolist(), key=str)
    elegidos = st.multiselect("Grupos", niveles, default=niveles[: (maximo or len(niveles))], key=f"n{clave}",
                              max_selections=maximo)
    return {str(n): df.loc[df[g] == n, v].dropna().to_numpy(float) for n in elegidos}


# ===========================================================================
# MÓDULO 1
# ===========================================================================
if modulo.startswith("1."):
    st.header("Módulo 1 · Estadística descriptiva y análisis exploratorio")
    M = elegir_muestras("m1")
    if not M:
        st.stop()
    tabla = de.tabla_resumen(M, alfa)
    st.subheader("Estadísticos descriptivos")
    st.dataframe(tabla.map(lambda v: f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v)).astype(str), width="stretch")
    c1, c2, c3 = st.columns(3)
    c1.metric("Muestras", len(M)); c2.metric("Observaciones totales", sum(len(v) for v in M.values()))
    c3.metric("Nivel de confianza", f"{100*(1-alfa):.1f}%")
    t1, t2, t3, t4, t5 = st.tabs(["Histograma", "Caja", "FDA empírica", "Q-Q normal", "Atípicos"])
    t1.plotly_chart(gr.histograma(M), width="stretch")
    t2.plotly_chart(gr.cajas(M), width="stretch")
    t3.plotly_chart(gr.ecdf(M), width="stretch")
    t4.plotly_chart(gr.qq(M), width="stretch")
    with t5:
        kiqr = st.number_input("Factor k del IQR", value=1.5, step=0.5)
        zl = st.number_input("Umbral |Z|", value=3.0, step=0.5)
        for k, v in M.items():
            at, (li, ls) = de.atipicos(v, kiqr, zl)
            st.markdown(f"**{k}** — cercas IQR: [{li:.4g}, {ls:.4g}] · atípicos detectados: {len(at)}")
            if len(at):
                st.dataframe(at, hide_index=True)
    with st.expander("Intervalo de confianza bootstrap (BCa) para media y mediana"):
        B = st.number_input("Réplicas bootstrap", 500, 20000, 2000, step=500)
        filas = []
        for k, v in M.items():
            for nom, f in (("Media", np.mean), ("Mediana", np.median)):
                r = de.ic_bootstrap(v, f, alfa, int(B))
                filas.append({"Muestra": k, "Estadístico": nom, "Valor": f(v), "IC BCa LI": r["BCa"][0],
                              "IC BCa LS": r["BCa"][1], "IC percentil LI": r["Percentil"][0], "IC percentil LS": r["Percentil"][1]})
        st.dataframe(pd.DataFrame(filas).round(4), hide_index=True)
    if st.button("➕ Agregar tabla descriptiva al informe"):
        guardar("Descriptiva", tabla, "Estadísticos descriptivos"); st.toast("Agregado")

# ===========================================================================
# MÓDULO 2
# ===========================================================================
elif modulo.startswith("2."):
    st.header("Módulo 2 · Evaluación de supuestos")
    M = elegir_muestras("m2")
    if not M:
        st.stop()
    ordenada = st.checkbox("Los datos están en orden temporal (aplicar Ljung-Box y ACF)", value=True)
    pareadas = st.checkbox("Las muestras son pareadas / relacionadas", value=False)
    tabla = su.evaluar(M, alfa, ordenada)
    st.dataframe(tabla.round(5), hide_index=True, width="stretch")
    st.subheader("🧭 Recomendación automática")
    for s in su.sugerir(tabla, len(M), pareadas, [len(v) for v in M.values()]):
        st.markdown(f"- {s}")
    st.info("La recomendación no restringe la selección: el usuario puede aplicar cualquier prueba en los módulos 3–5.")
    nom = st.selectbox("Serie para análisis de independencia", list(M))
    c1, c2 = st.columns(2)
    c1.plotly_chart(gr.serie(M[nom], nom), width="stretch")
    acf_df, banda = su.autocorrelacion(M[nom])
    c2.plotly_chart(gr.acf_plot(acf_df, banda), width="stretch")
    st.plotly_chart(gr.qq(M), width="stretch")
    if st.button("➕ Agregar tabla de supuestos al informe"):
        guardar("Supuestos", tabla, "Evaluación de supuestos"); st.toast("Agregado")

# ===========================================================================
# MÓDULO 3
# ===========================================================================
elif modulo.startswith("3."):
    st.header("Módulo 3 · Pruebas para una muestra")
    parametro = st.selectbox("Parámetro", ["Media / localización", "Mediana", "Varianza", "Proporción"])
    alt = selector_alternativa("alt3")
    if parametro != "Proporción":
        var = st.selectbox("Variable", num_cols, index=num_cols.index(UTILES[0]))
        x = df[var].dropna().to_numpy(float)
        st.caption(f"n = {len(x)}, media = {x.mean():.4g}, mediana = {np.median(x):.4g}, s = {x.std(ddof=1):.4g}")
    if parametro == "Media / localización":
        mu0 = st.number_input("Valor de referencia μ₀", value=float(np.round(x.mean(), 2)))
        pruebas = st.multiselect("Pruebas", ["t de Student", "Z (σ conocida)", "Wilcoxon de rangos con signo"],
                                 default=["t de Student", "Wilcoxon de rangos con signo"])
        dsp = efecto_especificado("d3")
        if "Z (σ conocida)" in pruebas:
            sigma = st.number_input("σ poblacional conocida", value=float(x.std(ddof=1)), min_value=1e-9)
        for p in pruebas:
            r = {"t de Student": lambda: um.prueba_t(x, mu0, alt, alfa, dsp),
                 "Z (σ conocida)": lambda: um.prueba_z(x, mu0, sigma, alt, alfa, dsp),
                 "Wilcoxon de rangos con signo": lambda: um.wilcoxon_una(x, mu0, alt, alfa, dsp)}[p]()
            mostrar_resultado(r, "Una muestra", clave=p); st.divider()
    elif parametro == "Mediana":
        m0 = st.number_input("Mediana de referencia M₀", value=float(np.round(np.median(x), 2)))
        mostrar_resultado(um.signos(x, m0, alt, alfa), "Una muestra", clave="sig")
    elif parametro == "Varianza":
        s0 = st.number_input("Varianza de referencia σ₀²", value=float(np.round(x.var(ddof=1), 2)), min_value=1e-9)
        re = efecto_especificado("r3", "Razón σ²/σ₀² para la potencia", 1.5)
        mostrar_resultado(um.chi2_varianza(x, s0, alt, alfa, re), "Una muestra", clave="var")
    else:
        modo = st.radio("Datos", ["Conteo (x éxitos de n)", "A partir de una variable"], horizontal=True)
        if modo.startswith("Conteo"):
            n = st.number_input("n", 1, 10**7, 100); xe = st.number_input("x (éxitos)", 0, int(n), 40)
        else:
            var = st.selectbox("Variable", df.columns)
            serie = df[var].dropna()
            if serie.dtype.kind in "fi" and serie.nunique() > 2:
                umbral = st.number_input("Éxito si valor >", value=float(serie.median()))
                exito = serie > umbral
            else:
                nivel = st.selectbox("Categoría de éxito", serie.unique()); exito = serie == nivel
            n, xe = int(len(exito)), int(exito.sum())
            st.caption(f"x = {xe}, n = {n}, p̂ = {xe/n:.4f}")
        p0 = st.number_input("p₀", 0.0001, 0.9999, 0.5)
        pe = efecto_especificado("p3", "Proporción verdadera supuesta para la potencia", 0.6)
        for r in (um.z_proporcion(xe, n, p0, alt, alfa, pe), um.binomial_exacta(xe, n, p0, alt, alfa, pe)):
            mostrar_resultado(r, "Una muestra", clave=r.prueba); st.divider()

# ===========================================================================
# MÓDULO 4
# ===========================================================================
elif modulo.startswith("4."):
    st.header("Módulo 4 · Pruebas para dos muestras")
    tipo = st.selectbox("Tipo de comparación", ["Dos muestras independientes (localización)", "Dos muestras pareadas",
                                                "Comparación de varianzas", "Comparación de distribuciones (KS)",
                                                "Dos proporciones independientes", "Dos proporciones pareadas (McNemar)"])
    if "proporciones" not in tipo:
        if tipo == "Dos muestras pareadas":
            c1, c2 = st.columns(2)
            a = c1.selectbox("Muestra 1 (x₁)", num_cols, index=max(0, len(num_cols) - 2))
            b = c2.selectbox("Muestra 2 (x₂)", num_cols, index=len(num_cols) - 1)
            if a == b:
                st.warning("Seleccione dos columnas diferentes para las muestras pareadas (p. ej., base 05_caudal_rio_Kootenay_pareado.csv)."); st.stop()
            sub = df[[a, b]].dropna(); M = {a: sub[a].to_numpy(float), b: sub[b].to_numpy(float)}
        else:
            M = elegir_muestras("m4", 2, 2)
        if len(M) != 2:
            st.info("Seleccione exactamente dos muestras."); st.stop()
        (n1, x1), (n2, x2) = M.items()
        st.plotly_chart(gr.cajas(M), width="stretch")
        alt = selector_alternativa("alt4")
        st.caption(f"Convención: el parámetro se expresa como **{n1} − {n2}** (o {n1}/{n2} para varianzas).")
        if tipo.startswith("Dos muestras independientes"):
            d0 = st.number_input("Diferencia de referencia Δ₀", value=0.0)
            pr = st.multiselect("Pruebas", ["t de Student (varianzas iguales)", "t de Welch", "Mann-Whitney U"],
                                default=["t de Welch", "Mann-Whitney U"])
            dsp = efecto_especificado("d4")
            st.warning("La t evalúa diferencia de **medias**; Mann-Whitney evalúa si una población tiende a valores mayores "
                       "(P(X>Y) ≠ 0.5), que equivale a diferencia de medianas solo si las formas son iguales.")
            for p in pr:
                r = {"t de Student (varianzas iguales)": lambda: dm.t_independiente(x1, x2, d0, alt, alfa, True, dsp),
                     "t de Welch": lambda: dm.t_independiente(x1, x2, d0, alt, alfa, False, dsp),
                     "Mann-Whitney U": lambda: dm.mann_whitney(x1, x2, alt, alfa, dsp)}[p]()
                mostrar_resultado(r, "Dos muestras", clave=p); st.divider()
            with st.expander("IC bootstrap de la diferencia de medias y medianas"):
                for nom, f in (("medias", np.mean), ("medianas", np.median)):
                    ic, _ = po.bootstrap_diferencia(x1, x2, f, alfa)
                    st.markdown(f"Diferencia de {nom}: **{f(x1)-f(x2):.4g}**, IC {100*(1-alfa):.0f}% percentil: [{ic[0]:.4g}, {ic[1]:.4g}]")
        elif tipo == "Dos muestras pareadas":
            d0 = st.number_input("Diferencia media de referencia Δ₀", value=0.0)
            dsp = efecto_especificado("d4p")
            for r in (dm.t_pareada(x1, x2, d0, alt, alfa, dsp), dm.wilcoxon_pareada(x1, x2, alt, alfa, dsp)):
                mostrar_resultado(r, "Dos muestras", clave=r.prueba); st.divider()
        elif tipo == "Comparación de varianzas":
            re = efecto_especificado("r4", "Razón σ₁²/σ₂² para la potencia", 2.0)
            mostrar_resultado(dm.f_varianzas(x1, x2, alt, alfa, re), "Dos muestras", clave="F"); st.divider()
            mostrar_resultado(dm.fligner(x1, x2, alfa=alfa), "Dos muestras", clave="FK")
        else:
            st.plotly_chart(gr.ecdf(M), width="stretch")
            mostrar_resultado(dm.ks_dos(x1, x2, alt, alfa), "Dos muestras", graficar=False, clave="KS")
    elif tipo == "Dos proporciones independientes":
        alt = selector_alternativa("alt4p")
        c1, c2 = st.columns(2)
        n1 = c1.number_input("n₁", 1, 10**7, 50); x1 = c1.number_input("x₁", 0, int(n1), 20)
        n2 = c2.number_input("n₂", 1, 10**7, 50); x2 = c2.number_input("x₂", 0, int(n2), 30)
        mostrar_resultado(dm.z_dos_proporciones(x1, n1, x2, n2, alt, alfa), "Dos muestras", clave="z2p"); st.divider()
        mostrar_resultado(dm.fisher_exacta([[x1, n1 - x1], [x2, n2 - x2]], alt, alfa), "Dos muestras", graficar=False, clave="fis")
    else:
        st.markdown("Tabla de pares: filas = condición 1 (Sí/No), columnas = condición 2 (Sí/No)")
        c1, c2 = st.columns(2)
        a = c1.number_input("Sí-Sí (a)", 0, value=10); b = c2.number_input("Sí-No (b)", 0, value=5)
        c = c1.number_input("No-Sí (c)", 0, value=15); d = c2.number_input("No-No (d)", 0, value=20)
        mostrar_resultado(dm.mcnemar([[a, b], [c, d]], alfa), "Dos muestras", clave="mcn")

# ===========================================================================
# MÓDULO 5
# ===========================================================================
elif modulo.startswith("5."):
    st.header("Módulo 5 · Comparación de múltiples muestras")
    diseno = st.radio("Diseño", key="dis5", options=["Grupos independientes (ANOVA / Kruskal-Wallis)", "Muestras relacionadas (Friedman)"], horizontal=True)
    if diseno.startswith("Grupos"):
        M = elegir_muestras("m5", 3)
        pocos = [k for k, v in M.items() if len(v) < 2]
        if pocos:
            st.warning(f"Se omiten grupos con menos de 2 datos: {', '.join(map(str, pocos))}. "
                       "Sugerencia: use la base 07_caudal_quebradas_Pierce_WA.csv o cuarto_siglo en la base del Nilo.")
            M = {k: v for k, v in M.items() if len(v) >= 2}
        if len(M) < 3:
            st.info("Seleccione tres o más grupos."); st.stop()
        st.plotly_chart(gr.cajas(M), width="stretch")
        sup = su.evaluar(M, alfa, False)
        with st.expander("Supuestos y recomendación", expanded=True):
            st.dataframe(sup[["Muestra", "Prueba", "Estadístico", "Valor-p", "¿Cumple? (p ≥ α)"]].round(4), hide_index=True)
            for s in su.sugerir(sup, len(M), tamanos=[len(v) for v in M.values()]):
                st.markdown(f"- {s}")
        t1, t2, t3 = st.tabs(["ANOVA de un factor", "ANOVA de Welch", "Kruskal-Wallis"])
        with t1:
            fe = efecto_especificado("f5", "f de Cohen para la potencia", 0.25)
            r = mu.anova_un_factor(M, alfa, fe)
            st.markdown(f"**H₀:** {r.h0}  \n**H₁:** {r.h1}  \nMedia global = {r.extra['Media global']:.4g}")
            st.dataframe(r.extra["Tabla ANOVA"].round(5), hide_index=True)
            c1, c2, c3 = st.columns(3)
            c1.metric("η²", f"{r.efecto:.4f}"); c2.metric("ω²", f"{r.extra['ω²']:.4f}"); c3.metric("Potencia", f"{r.potencia:.3f}")
            mostrar_resultado(r, "Múltiples", clave="anova")
            st.plotly_chart(gr.medias_ic(r.extra["Medias por grupo"]), width="stretch")
            st.subheader("Post hoc de Tukey HSD")
            tk = mu.tukey(M, alfa); st.dataframe(tk.round(5), hide_index=True)
            st.plotly_chart(gr.matriz_calor(mu.matriz_pvalores(tk, list(M)), alfa), width="stretch", key="mt")
            if st.button("➕ Agregar Tukey al informe"):
                guardar("Múltiples", tk, "Post hoc de Tukey"); st.toast("Agregado")
        with t2:
            r = mu.anova_welch(M, alfa); mostrar_resultado(r, "Múltiples", clave="welch")
            st.subheader("Post hoc de Games-Howell")
            gh = mu.games_howell(M, alfa); st.dataframe(gh.round(5), hide_index=True)
            st.plotly_chart(gr.matriz_calor(mu.matriz_pvalores(gh, list(M)), alfa), width="stretch", key="mg")
            if st.button("➕ Agregar Games-Howell al informe"):
                guardar("Múltiples", gh, "Post hoc de Games-Howell"); st.toast("Agregado")
        with t3:
            r = mu.kruskal_wallis(M, alfa)
            st.dataframe(r.extra["Rangos por grupo"].round(4), hide_index=True)
            st.caption(f"H sin corrección = {r.extra['H sin corrección']:.4f}; factor de corrección por empates "
                       f"C = {r.extra['Factor de corrección C']:.5f}; η²_H = {r.extra['η²_H']:.4f}")
            mostrar_resultado(r, "Múltiples", clave="kw")
            met = st.radio("Corrección por comparaciones múltiples", ["holm", "bonferroni"], horizontal=True)
            dn = mu.dunn(M, alfa, met); st.subheader("Prueba de Dunn"); st.dataframe(dn.round(5), hide_index=True)
            st.plotly_chart(gr.matriz_calor(mu.matriz_pvalores(dn, list(M)), alfa), width="stretch", key="md")
            if st.button("➕ Agregar Dunn al informe"):
                guardar("Múltiples", dn, "Post hoc de Dunn"); st.toast("Agregado")
    else:
        st.caption("Seleccione columnas = tratamientos; cada fila es un bloque (p. ej., un año).")
        sel = st.multiselect("Tratamientos (≥ 3 columnas)", num_cols,
                             default=[c for c in num_cols if c not in ("anio", "año")][:4])
        if len(sel) < 3:
            st.stop()
        T = df[sel].dropna()
        st.plotly_chart(gr.cajas({c: T[c].to_numpy() for c in sel}), width="stretch")
        r = mu.friedman(T, alfa)
        st.dataframe(r.extra["Rangos"].round(4), hide_index=True)
        mostrar_resultado(r, "Múltiples", clave="fr")

# ===========================================================================
# MÓDULO 6
# ===========================================================================
elif modulo.startswith("6."):
    st.header("Módulo 6 · Proporciones y datos categóricos")
    entrada = st.radio("Tipo de entrada", ["Observaciones individuales (dos columnas categóricas)",
                                           "Tabla de contingencia (frecuencias)", "Múltiples proporciones (éxitos y totales)"])
    if entrada.startswith("Observaciones"):
        if len(cat_cols) < 2:
            st.warning("Esta base no tiene dos variables categóricas. Use la base 08_fallas_diques_rio_Mississippi.csv "
                       "o elija «Tabla de contingencia» / «Múltiples proporciones».")
            st.stop()
        c1, c2 = st.columns(2)
        orden = sorted(cat_cols, key=lambda c: (df[c].nunique(), list(df.columns).index(c)))
        f = c1.selectbox("Variable fila", orden, index=1 if len(orden) > 1 else 0)
        c = c2.selectbox("Variable columna", [x for x in orden if x != f])
        tabla = pd.crosstab(df[f], df[c])
    elif entrada.startswith("Tabla"):
        txt = st.text_area("Tabla (filas separadas por salto de línea, columnas por tabulador o espacio; primera fila y "
                           "columna = etiquetas)", "Grupo\tFalla\tNo_falla\nCon_sedimentos\t23\t19\nSin_sedimentos\t18\t22")
        tabla = pd.read_csv(io.StringIO(txt), sep=r"\s+", index_col=0)
    else:
        txt = st.text_area("Grupo, éxitos, total (una línea por grupo)", "A,12,40\nB,20,42\nC,28,45")
        filas = [l.split(",") for l in txt.strip().splitlines()]
        r = ca.multiples_proporciones([int(x[1]) for x in filas], [int(x[2]) for x in filas], [x[0] for x in filas], alfa)
        st.dataframe(r.extra["Proporciones"].round(4), hide_index=True)
        mostrar_resultado(r, "Categóricos", clave="mp"); st.stop()
    st.dataframe(tabla, width="content")
    tipo = st.radio("Diseño del estudio", ["independencia", "homogeneidad"], horizontal=True,
                    help="Independencia: una muestra clasificada en dos variables. Homogeneidad: muestras de varias "
                         "poblaciones (filas) con totales fijados por diseño.")
    r = ca.chi2_tabla(tabla, alfa, tipo)
    c1, c2 = st.columns(2)
    c1.markdown("**Frecuencias esperadas**"); c1.dataframe(r.extra["Esperadas"].round(3))
    c2.markdown("**Residuos estandarizados ajustados** (|r| > 1.96 ⇒ celda significativa)")
    c2.dataframe(r.extra["Residuos estandarizados ajustados"].round(3).style.map(
        lambda v: "background-color:#f8b4b4" if abs(v) > 1.96 else ""))
    mostrar_resultado(r, "Categóricos", clave="chi")
    if tabla.shape == (2, 2):
        st.divider()
        st.markdown("**Prueba exacta de Fisher y medidas de asociación (fila 1 = expuestos, columna 1 = evento)**")
        mostrar_resultado(dm.fisher_exacta(tabla.to_numpy(), "two-sided", alfa), "Categóricos", graficar=False, clave="fis6")
        O = tabla.to_numpy(); r1 = dm.z_dos_proporciones(O[0, 0], O[0].sum(), O[1, 0], O[1].sum(), "two-sided", alfa)
        st.markdown(f"IC {100*(1-alfa):.0f}% de p₁ − p₂ (Newcombe): [{r1.ic[0]:.4f}, {r1.ic[1]:.4f}]")

# ===========================================================================
# MÓDULO 7
# ===========================================================================
elif modulo.startswith("7."):
    st.header("Módulo 7 · Bondad de ajuste")
    var = st.selectbox("Variable", num_cols, index=num_cols.index(UTILES[0]))
    x = df[var].dropna().to_numpy(float)
    clase = st.radio("Tipo de variable", ["Continua", "Discreta (conteos)"], horizontal=True)
    if clase == "Continua":
        dists = st.multiselect("Distribuciones", list(aj.CONTINUAS), default=list(aj.CONTINUAS))
        c1, c2 = st.columns(2)
        metodo = c1.radio("Estimación de parámetros", ["MV", "MM"], format_func=lambda m: {
            "MV": "Máxima verosimilitud", "MM": "Método de momentos"}[m], horizontal=True)
        B = c2.number_input("Réplicas bootstrap paramétrico (valores-p KS/CvM/AD)", 49, 2000, 199, step=50)
        st.caption("Como los parámetros se estiman con la misma muestra, los valores-p de KS, CvM y AD se calculan por "
                   "bootstrap paramétrico (re-estimando en cada réplica). En χ² se descuentan los parámetros de los gl.")
        if metodo == "MM":
            dists = [d for d in dists if d not in ("Weibull", "GEV")]
            st.info("Weibull y GEV se estiman solo por máxima verosimilitud.")
        with st.spinner("Ajustando distribuciones y simulando..."):
            tabla, modelos = ajuste_cacheado(tuple(x), tuple(dists), metodo, alfa, int(B))
        st.subheader("Tabla comparativa")
        st.dataframe(tabla.round(4), hide_index=True, width="stretch")
        acept = tabla[tabla["¿Aceptable?"] == "Sí"].Distribución.tolist()
        if acept:
            st.success(f"Distribuciones NO rechazadas por KS, CvM y AD (α = {alfa}): {', '.join(acept)}. "
                       f"Mejor según el rango promedio de AIC, BIC, RMSE y A²: **{tabla.iloc[0].Distribución}**.")
        else:
            st.error("Ninguna distribución supera las tres pruebas EDF; revise datos atípicos o mezclas de poblaciones.")
        sel = st.multiselect("Distribuciones a graficar", list(modelos), default=list(modelos)[:3])
        st.plotly_chart(gr.ajuste_fda(x, modelos, sel), width="stretch")
        st.plotly_chart(gr.grafico_retorno(x, modelos, sel), width="stretch")
        st.subheader("Probabilidades, cuantiles y períodos de retorno")
        elegida = st.selectbox("Distribución", list(tabla.Distribución))
        c1, c2 = st.columns(2)
        with c1:
            T = st.text_input("Períodos de retorno (años)", "2, 5, 10, 25, 50, 100, 500")
            Ts = [float(t) for t in T.split(",") if t.strip()]
            pr = aj.periodos_retorno(modelos[elegida], Ts)
            if st.checkbox("Calcular IC bootstrap de los cuantiles (más lento)"):
                ics = [aj.ic_cuantil_bootstrap(x, elegida, t, metodo, alfa, 300) for t in Ts]
                pr["IC LI"] = [i[0] for i in ics]; pr["IC LS"] = [i[1] for i in ics]
            st.dataframe(pr.round(4), hide_index=True)
        with c2:
            v = st.number_input("Valor x", value=float(np.round(np.percentile(x, 90), 2)))
            st.json({k: round(float(v_), 5) for k, v_ in aj.prob_valor(modelos[elegida], v).items()})
            pp = st.number_input("Probabilidad de no excedencia p", 0.001, 0.999, 0.99)
            st.metric(f"Cuantil x_p ({elegida})", f"{modelos[elegida].ppf(pp):.4g}")
        if st.button("➕ Agregar tabla de ajuste y períodos de retorno al informe"):
            guardar("Bondad de ajuste", tabla, f"Bondad de ajuste – {var}")
            guardar("Bondad de ajuste", pr, f"Períodos de retorno – {elegida}"); st.toast("Agregado")
    else:
        if not np.allclose(x, np.round(x)) or x.min() < 0:
            st.error("La variable debe contener conteos enteros no negativos.")
            st.stop()
        N = st.number_input("Número de ensayos N (Binomial)", 1, 10**6, int(x.max()))
        tabla, modelos, txt = aj.evaluar_discretas(x, N, alfa)
        st.caption(txt); st.dataframe(tabla.round(4), hide_index=True)

# ===========================================================================
# MÓDULO 8
# ===========================================================================
elif modulo.startswith("8."):
    st.header("Módulo 8 · Correlación")
    c1, c2 = st.columns(2)
    otras = [c for c in num_cols if c != UTILES[0]]
    vx = c1.selectbox("Variable X", num_cols, index=num_cols.index(UTILES[0]))
    y_def = UTILES[-1] if UTILES[-1] != vx else (otras[0] if otras else vx)
    vy = c2.selectbox("Variable Y", num_cols, index=num_cols.index(y_def))
    if vx == vy or len(num_cols) < 2:
        st.warning("Seleccione dos variables numéricas DIFERENTES. Sugerencia: use la base "
                   "06_salinidad_vs_caudal_Pamlico.csv (salinidad vs. caudal de descarga).")
        st.stop()
    sub = df[[vx, vy]].dropna()
    if len(sub) < 4 or sub[vx].nunique() < 3 or sub[vy].nunique() < 3:
        st.warning("Se requieren al menos 4 pares con valores no constantes en ambas variables."); st.stop()
    st.plotly_chart(gr.dispersion(sub[vx], sub[vy], vx, vy), width="stretch")
    alt = selector_alternativa("alt8")
    rho = efecto_especificado("rho8", "ρ verdadero supuesto para la potencia", 0.3)
    for met in st.multiselect("Métodos", ["pearson", "spearman", "kendall"], default=["pearson", "spearman", "kendall"]):
        mostrar_resultado(co.correlacion(sub[vx], sub[vy], met, alt, alfa, rho), "Correlación", clave=met); st.divider()

# ===========================================================================
# MÓDULO 9
# ===========================================================================
elif modulo.startswith("9."):
    st.header("Análisis complementario · Potencia y tamaño mínimo de muestra")
    tipo = st.selectbox("Diseño", ["t1", "t2", "prop2", "anova", "chi2"], format_func=lambda t: {
        "t1": "t una muestra / pareada (d)", "t2": "t dos muestras independientes (d)", "prop2": "Dos proporciones (h)",
        "anova": "ANOVA un factor (f)", "chi2": "Chi-cuadrado (w)"}[t])
    c1, c2, c3 = st.columns(3)
    ef = c1.number_input("Tamaño del efecto de interés", value=0.5 if tipo in ("t1", "t2", "prop2") else 0.25, step=0.05)
    pot = c2.slider("Potencia deseada (1 − β)", 0.5, 0.99, 0.8)
    k = c3.number_input("Grupos / celdas (ANOVA, χ²)", 2, 50, 3)
    alt = selector_alternativa("alt9")
    if tipo == "t1":
        st.markdown("Ayuda: para detectar una diferencia Δ en unidades físicas, d = Δ / σ.")
    res = po.tamano_muestra(tipo, ef, alfa, pot, alt, k)
    for kk, v in res.items():
        st.metric(kk, v)
    st.plotly_chart(gr.curva_pot(po.curva_potencia(tipo, ef, alfa, 200, alt, k), pot), width="stretch")
    st.markdown("Referencias de Cohen: d = 0.2/0.5/0.8; f = 0.10/0.25/0.40; w = 0.10/0.30/0.50 (pequeño/mediano/grande).")

# ===========================================================================
# MÓDULO 10 — EXPORTACIÓN
# ===========================================================================
else:
    st.header("Exportar resultados")
    H = st.session_state.historial
    if not H:
        st.info("Aún no hay resultados. Use el botón «➕ Agregar al informe» en cada módulo.")
        st.stop()
    resumen = []
    for mod, obj, tit, hora in H:
        if hasattr(obj, "como_dict"):
            d = obj.como_dict(); d = {"Módulo": mod, "Hora": hora, **d}; resumen.append(d)
    if resumen:
        st.dataframe(pd.DataFrame(resumen), hide_index=True, width="stretch")
    # Excel
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        if resumen:
            pd.DataFrame(resumen).to_excel(w, sheet_name="Pruebas", index=False)
        for i, (mod, obj, tit, hora) in enumerate(H):
            if isinstance(obj, pd.DataFrame):
                obj.to_excel(w, sheet_name=f"T{i+1}_{tit[:25]}".replace("/", "-"))
            elif hasattr(obj, "extra"):
                for k, v in obj.extra.items():
                    if isinstance(v, pd.DataFrame):
                        v.to_excel(w, sheet_name=f"T{i+1}_{k[:25]}".replace("/", "-"))
    st.download_button("⬇️ Descargar Excel", buf.getvalue(), "resultados_dashboard.xlsx")
    # HTML
    html = ["<html><head><meta charset='utf-8'><title>Informe</title><style>body{font-family:Arial;margin:30px}"
            "table{border-collapse:collapse}td,th{border:1px solid #999;padding:4px 8px}</style></head><body>",
            f"<h1>Informe de análisis estadístico</h1><p>Generado: {dt.datetime.now():%Y-%m-%d %H:%M}</p>"]
    for mod, obj, tit, hora in H:
        html.append(f"<h2>{mod}: {tit}</h2>")
        if hasattr(obj, "como_dict"):
            html.append(pd.DataFrame(obj.como_dict().items(), columns=["Resultado", "Valor"]).to_html(index=False))
        else:
            html.append(obj.to_html())
    html.append("</body></html>")
    st.download_button("⬇️ Descargar informe HTML", "".join(html).encode("utf-8"), "informe_dashboard.html", "text/html")
    if st.button("🗑️ Vaciar informe"):
        st.session_state.historial = []; st.rerun()
