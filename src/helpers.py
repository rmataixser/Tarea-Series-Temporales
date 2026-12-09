import pandas as pd

def cargar_datos(ruta="coca_cola_earnings.csv"):
    """Lee el CSV (separador ';', decimal ',') y devuelve un df con índice temporal."""
    df = pd.read_csv(ruta, sep=";", decimal=",")
    df["anntime"] = pd.to_datetime(df["anntime"].astype(str), format="%Y%m%d")
    df = df.set_index("anntime").sort_index()
    return df