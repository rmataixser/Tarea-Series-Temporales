import matplotlib.pyplot as plt
import pandas as pd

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