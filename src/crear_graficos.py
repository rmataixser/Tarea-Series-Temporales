import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def grafico_temporal(df, columna="value",
                     titulo="Beneficios trimestrales por acción - Coca-Cola",
                     ylabel="EPS (USD)", figsize=(12, 5), ax=None):
    """
    Dibuja el gráfico temporal de una serie.

    df      : DataFrame con índice de fechas (o con columna 'anntime').
    columna : columna a representar (por defecto 'value').
    ax      : eje opcional, para usarlo dentro de una figura con subplots.
    """
    datos = df.copy()

    # Si las fechas vienen como columna y no como índice, las convertimos
    if not isinstance(datos.index, pd.DatetimeIndex):
        if "anntime" in datos.columns:
            datos["anntime"] = pd.to_datetime(datos["anntime"].astype(str), format="%Y%m%d")
            datos = datos.set_index("anntime")
        else:
            raise ValueError("El df necesita un índice de fechas o una columna 'anntime'.")

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    ax.plot(datos.index, datos[columna], marker="o", markersize=3, linewidth=1.2)
    ax.set_title(titulo)
    ax.set_xlabel("Fecha")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    return ax


def graficos_acf_pacf(serie, lags=24, titulo=""):
    """Dibuja la ACF y la PACF de una serie, una al lado de la otra."""
    serie = serie.dropna()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))

    plot_acf(serie, lags=lags, ax=ax1, zero=False)
    plot_pacf(serie, lags=lags, ax=ax2, zero=False, method="ywm")

    ax1.set_title(f"ACF {titulo}")
    ax2.set_title(f"PACF {titulo}")
    plt.tight_layout()
    return fig

def grafico_prediccion(y, predicciones, intervalo=None, etiqueta_intervalo="Intervalo 95 %",
                       desde=None,
                       titulo="Predicción fuera de muestra (24 trimestres)",
                       ylabel="EPS (USD)", figsize=(12, 5), ax=None):
    """
    Dibuja la serie real frente a una o varias predicciones fuera de muestra.

    y            : Series completa en USD (entrenamiento + prueba).
    predicciones : dict {"nombre": Series de predicciones con índice de fechas}.
    intervalo    : DataFrame opcional con columnas 'inferior' y 'superior'
                   (se sombrea, p. ej. el intervalo al 95 % de un modelo).
    etiqueta_intervalo : texto de la leyenda para el intervalo.
    desde        : fecha desde la que se dibuja la serie real (None = toda).
    ax           : eje opcional, para usarlo dentro de una figura con subplots.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    datos = y if desde is None else y.loc[desde:]
    ax.plot(datos.index, datos.values, color="black", marker="o",
            markersize=3, linewidth=1.2, label="Real")

    estilos = ["--", ":", "-."]
    for i, (nombre, pred) in enumerate(predicciones.items()):
        ax.plot(pred.index, pred.values, linestyle=estilos[i % len(estilos)],
                marker="s", markersize=3, linewidth=1.4, label=nombre)

    if intervalo is not None:
        ax.fill_between(intervalo.index, intervalo["inferior"],
                        intervalo["superior"], alpha=0.15,
                        label=etiqueta_intervalo)

    primera = next(iter(predicciones.values())).index[0]
    ax.axvline(primera, color="grey", linewidth=0.8)
    ax.set_title(titulo)
    ax.set_xlabel("Fecha")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    return ax
