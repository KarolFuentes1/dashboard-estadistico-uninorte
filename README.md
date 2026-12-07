# Dashboard de análisis estadístico y pruebas de hipótesis

Universidad del Norte · Doctorado en Ingeniería Civil
Asignatura: Diseño y Análisis Estadístico · Profesor: Humberto Ávila
Autora: Karol Lucía Fuentes Escobar

## Ejecución rápida

```bash
pip install -r requirements.txt
streamlit run app.py          # o: python -m streamlit run app.py
```

La aplicación se abre en http://localhost:8501.

## Contenido

| Carpeta / archivo | Descripción |
|---|---|
| `app.py` | Interfaz Streamlit (10 módulos) |
| `motor/` | Motor estadístico: descriptiva, supuestos, una muestra, dos muestras, múltiples, categóricos, ajuste, correlación, potencia, gráficos |
| `datos/` | 8 bases de datos hidrológicas (CSV) y `bases_de_datos_caudales.xlsx` |
| `validacion/validar.py` | Casos de estudio, verificación cruzada y simulación Monte Carlo (≈ 4 min) |
| `validacion/figuras.py` | Figuras del informe |
| `validacion/salidas/` | Tablas de resultados (CSV) generadas por `validar.py` |
| `documentos/` | Manual de usuario, fundamentos matemáticos e informe de validación (.docx) y sus scripts generadores |

## Reproducir la validación

```bash
python validacion/validar.py
python validacion/figuras.py
```
