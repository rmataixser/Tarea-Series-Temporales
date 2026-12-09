# Arquitectura del proyecto · Tarea Series Temporales

Beneficios trimestrales por acción (EPS) de Coca-Cola, 1T 1983 – 3T 2009 (107 observaciones).

Este documento explica cómo está organizado el proyecto y qué reglas seguimos. Léelo antes de añadir código, o pásaselo entero a una IA junto con tu petición (al final hay un prompt preparado).

---

## 1. Idea general

- **La lógica reutilizable va en `src/`** (funciones en archivos `.py`).
- **Los notebooks solo orquestan**: cargan datos, llaman a funciones de `src/`, muestran resultados y explican conclusiones en markdown.
- Si un trozo de código se va a usar en más de un notebook (cargar, transformar, graficar, diagnosticar), **se convierte en función de `src/`** en lugar de copiarse.
- Todos usamos los mismos datos, la misma transformación y los mismos gráficos, para que los resultados sean comparables y el PDF quede homogéneo.

---

## 2. Estructura de carpetas

```
Tarea-Series-Temporales/
├── data/
│   └── coca_cola_earnings.csv     # datos originales (no se modifican)
├── src/
│   ├── helpers.py                 # carga de datos y transformaciones
│   └── crear_graficos.py          # funciones de gráficos estándar
├── notebooks/                     # un notebook por parte del trabajo
│   ├── modelo_A.ipynb             # Parte 2 · Modelo A (Box-Jenkins)
│   └── ...                        # resto de partes
└── ARQUITECTURA.md                # este documento
```

> Los notebooks están **un nivel por debajo** de la raíz. Por eso usan `../data/...` y añaden la carpeta padre al `sys.path` para poder importar `src`.

### Los datos

`data/coca_cola_earnings.csv`:
- separador `;` y decimal `,`
- columna `anntime`: fecha en formato `YYYYMMDD`
- columna `value`: EPS en USD

**Nunca se leen con `pd.read_csv` directamente**: siempre con `cargar_datos()` (ver abajo).

---

## 3. Módulos de `src/`

### 3.1 `src/helpers.py`: datos y transformaciones

| Función | Qué hace | Devuelve |
|---|---|---|
| `cargar_datos(ruta)` | Lee el CSV (`;`, `,`), convierte `anntime` a fecha, lo pone como índice y ordena | `DataFrame` con índice temporal y columna `value` |
| `transformar(...)` | **Pendiente de añadir.** Aplica la transformación acordada en la parte 1 | `Series` transformada, sin NaN |

**Transformación acordada (parte 1):** logaritmo + 1 diferencia regular + 1 diferencia estacional (S = 4). Tras transformar, ADF p-valor ≈ 4,9e-05 → estacionaria.

Propuesta de firma para `transformar` (a confirmar al implementarla):

```python
import numpy as np

def transformar(y, log=True, d=1, D=1, s=4):
    """
    Aplica la transformación estándar del proyecto.

    y   : Series original (p. ej. df["value"]).
    log : si True, toma logaritmo antes de diferenciar.
    d   : nº de diferencias regulares.
    D   : nº de diferencias estacionales.
    s   : periodo estacional (4 = trimestral).
    """
    z = np.log(y) if log else y.copy()
    for _ in range(d):
        z = z.diff()
    for _ in range(D):
        z = z.diff(s)
    return z.dropna()
```

Cuando exista, en los notebooks se sustituye:

```python
z = np.log(y).diff().diff(S).dropna()
```

por:

```python
z = transformar(y)
```

### 3.2 `src/crear_graficos.py`: gráficos estándar

| Función | Qué hace | Devuelve |
|---|---|---|
| `grafico_temporal(df, columna="value", titulo=..., ylabel="EPS (USD)", figsize=(12,5), ax=None)` | Gráfico temporal de una serie. Acepta índice de fechas o columna `anntime`. Admite `ax` para subplots | `ax` |
| `graficos_acf_pacf(serie, lags=24, titulo="")` | ACF y PACF lado a lado (sin el retardo 0; PACF con `method="ywm"`) | `fig` |

Reglas de los gráficos:
- **Para ACF/PACF se usa siempre `graficos_acf_pacf`**, no `plot_acf`/`plot_pacf` sueltos. Así todos los gráficos del PDF son iguales.
- El `titulo` se añade detrás de "ACF"/"PACF", con el formato `"- Descripción"`. Por ejemplo, `"- Serie original"`, `"- Serie transformada"` o `"- Residuos modelo A"`.
- Las funciones **no llaman a `plt.show()`**: lo hace el notebook.
- Si añades un gráfico nuevo que se repite (p. ej. diagnosis de residuos), créalo aquí con la misma forma: parámetros con valores por defecto, docstring, devuelve `ax` o `fig`.

---

## 4. Plantilla de los notebooks

Cada notebook de modelo sigue la metodología **Box-Jenkins** con estas secciones numeradas:

| Sección | Contenido |
|---|---|
| **0. Datos y configuración** | Imports, `sys.path`, constantes, carga de datos, gráfico temporal y ACF/PACF de la serie original |
| **1. Transformación** | Transformación acordada, gráfico de `z`, test ADF (H0: no estacionaria) |
| **2. Identificación** | ACF/PACF de `z` y elección del orden SARIMA (p,d,q)(P,D,Q)4 |
| **3. Estimación** | `SARIMAX` por máxima verosimilitud y tabla de parámetros |
| **4. Diagnosis** | Residuos: ¿ruido blanco? (Ljung-Box), ¿normales? (Shapiro). Si fallan, volver al paso 2 |
| **5. Resumen** | Tabla para el PDF y datos para la parte 4 (predicción) |

Tras cada bloque de código va una celda markdown con la **interpretación** (qué se ve y qué se decide). Los huecos pendientes se marcan con `_(rellenar: ...)_`.

### Celda de configuración estándar

```python
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import shapiro
import warnings
warnings.filterwarnings("ignore")

sys.path.append(str(Path.cwd().parent))

from src.helpers import cargar_datos
from src.crear_graficos import grafico_temporal, graficos_acf_pacf

NLAGS = 24   # retardos en los gráficos de ACF y PACF
S = 4        # periodo estacional (datos trimestrales)
```

### Fragmentos estándar

```python
# Carga
df = cargar_datos("../data/coca_cola_earnings.csv")
y = df["value"]

# Serie original
grafico_temporal(df)
plt.show()
graficos_acf_pacf(y, lags=NLAGS, titulo="- Serie original")
plt.show()

# Serie transformada
z = np.log(y).diff().diff(S).dropna()   # → z = transformar(y) cuando exista
graficos_acf_pacf(z, lags=NLAGS, titulo="- Serie transformada")
plt.show()

# Estacionariedad
adf = sm.tsa.stattools.adfuller(z, maxlag=10)
print("Estadístico:", adf[0])
print("p-valor:", adf[1])   # < 0.05 → estacionaria
```

### Regla clave de la estimación

**El modelo se ajusta sobre `np.log(y)`, no sobre `z`.** Las diferencias (`d`, `D`) las hace `SARIMAX` a partir del orden:

```python
ORDEN = (0, 1, 1)
ORDEN_ESTACIONAL = (0, 1, 1, S)
modelo = SARIMAX(np.log(y), order=ORDEN, seasonal_order=ORDEN_ESTACIONAL)
ajuste = modelo.fit(disp=False)
print(ajuste.summary())
```

`z` sirve solo para **identificar** el modelo (ACF/PACF, ADF). Las predicciones vuelven a la escala original con `np.exp()`.

---

## 5. Convenciones de código

- **Idioma:** español en nombres de funciones, variables, docstrings, comentarios y títulos de gráficos (`cargar_datos`, `grafico_temporal`, `titulo`...).
- **Nombres:** `snake_case` para funciones y variables; `MAYUSCULAS` para constantes (`NLAGS`, `S`, `ORDEN`).
- **Variables comunes:** `df` (DataFrame cargado), `y` (serie original `df["value"]`), `z` (serie transformada), `modelo` y `ajuste` (SARIMAX y su resultado).
- **Funciones:** con docstring que explique parámetros, parámetros con valores por defecto sensatos, y que **devuelvan** el resultado (no lo impriman ni lo muestren).
- **Rutas:** relativas desde el notebook (`../data/...`). Nada de rutas absolutas tipo `D:/Universidad/...`.
- **No duplicar:** si vas a copiar código de otro notebook, conviértelo en función de `src/`.
- **Datos:** el CSV de `data/` no se modifica nunca.

---

## 6. Flujo de trabajo con Git

- `main` es la rama común: debe estar siempre funcionando.
- Cada uno trabaja en **su propia rama** (p. ej. `ricardo`).
- Para incorporar lo de los demás a tu rama:
  ```bash
  git checkout tu_rama
  git fetch origin
  git merge origin/main      # resolver conflictos aquí, no en main
  git push origin tu_rama
  ```
- Para llevar tu trabajo a `main`: **Pull Request** en GitHub (base `main` ← compare `tu_rama`).
- Avisad antes de mergear a `main` para no pisaros.
- Si cambias algo de `src/` (firma de una función, nombre...), avísalo: afecta a todos los notebooks.
