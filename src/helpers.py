import pandas as pd
import numpy as np

def cargar_datos(ruta="coca_cola_earnings.csv"):
    """Lee el CSV (separador ';', decimal ',') y devuelve un df con índice temporal."""
    df = pd.read_csv(ruta, sep=";", decimal=",")
    df["anntime"] = pd.to_datetime(df["anntime"].astype(str), format="%Y%m%d")
    df = df.set_index("anntime").sort_index()
    return df

def transformar(y, log=True, d=1, D=1, s=4):
    """
    Aplica la transformación estándar del proyecto (por defecto: log, Δ y Δ4).

    y   : Series original (p. ej. df["value"]).
    log : si True, toma logaritmo antes de diferenciar.
    d   : nº de diferencias regulares.
    D   : nº de diferencias estacionales.
    s   : periodo estacional (4 = trimestral).

    Devuelve la serie transformada sin NaN.
    """
    z = np.log(y) if log else y.copy()
    for _ in range(d):
        z = z.diff()
    for _ in range(D):
        z = z.diff(s)
    return z.dropna()