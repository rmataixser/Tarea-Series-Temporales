import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def dividir_muestra(y, n_test=24):
    """
    Separa la serie en entrenamiento y prueba (los últimos n_test valores).

    y      : Series original (p. ej. df["value"]).
    n_test : nº de observaciones que se dejan fuera de la muestra.

    Devuelve (entrenamiento, prueba).
    """
    return y.iloc[:-n_test], y.iloc[-n_test:]


def ajustar_sarima(y_entrenamiento, orden, orden_estacional):
    """
    Estima un SARIMA por máxima verosimilitud sobre log(y).

    Se ajusta sobre los valores (sin fechas) porque las fechas de la serie son
    días de anuncio y no tienen una frecuencia fija; así SARIMAX puede predecir.

    y_entrenamiento  : Series en USD con los datos de estimación.
    orden            : (p, d, q).
    orden_estacional : (P, D, Q, s).

    Devuelve el resultado del ajuste (SARIMAXResults).
    """
    modelo = SARIMAX(np.log(y_entrenamiento.values), order=orden,
                     seasonal_order=orden_estacional)
    return modelo.fit(disp=False)


def predecir(ajuste, fechas, alpha=0.05):
    """
    Predice len(fechas) pasos desde el final de la muestra de estimación.

    ajuste : resultado de ajustar_sarima.
    fechas : índice de fechas de los trimestres a predecir.
    alpha  : nivel para el intervalo de predicción (0,05 → 95 %).

    Devuelve un DataFrame en USD (se deshace el logaritmo con np.exp) con las
    columnas 'prediccion', 'inferior' y 'superior'.
    """
    pred = ajuste.get_forecast(len(fechas))
    intervalo = pred.conf_int(alpha=alpha)
    return pd.DataFrame({"prediccion": np.exp(pred.predicted_mean),
                         "inferior": np.exp(intervalo[:, 0]),
                         "superior": np.exp(intervalo[:, 1])},
                        index=fechas)


def errores_por_horizonte(real, prediccion, horizontes=(1, 4, 8, 12, 24)):
    """
    Errores de una predicción hecha desde un único origen, acumulados hasta
    cada horizonte: el error a horizonte h usa los h primeros trimestres.

    real       : Series con los valores observados (USD).
    prediccion : Series o array con las predicciones (USD), mismo orden.
    horizontes : horizontes (en trimestres) a los que se calcula el error.

    Devuelve un DataFrame con RMSE, MAE (USD) y MAPE (%) por horizonte.
    """
    e = np.asarray(real) - np.asarray(prediccion)
    r = np.asarray(real)
    filas = {h: {"RMSE": np.sqrt(np.mean(e[:h] ** 2)),
                 "MAE": np.mean(np.abs(e[:h])),
                 "MAPE (%)": 100 * np.mean(np.abs(e[:h] / r[:h]))}
             for h in horizontes}
    return pd.DataFrame(filas).T.rename_axis("Horizonte")


def errores_origen_movil(ajuste, y, n_entrenamiento, horizontes=(1, 4, 8)):
    """
    Errores a horizonte h con origen móvil y parámetros fijos.

    Para cada origen t del periodo de prueba se predice el trimestre t + h con
    los parámetros estimados en el entrenamiento (no se reestiman), usando los
    datos observados hasta t. Así cada horizonte tiene varios errores y no uno
    solo, y nunca se usa información posterior al origen.

    ajuste          : resultado de ajustar_sarima (sobre el entrenamiento).
    y               : Series completa en USD.
    n_entrenamiento : nº de observaciones de entrenamiento.
    horizontes      : horizontes (en trimestres).

    Devuelve un DataFrame con RMSE, MAE (USD) y nº de errores por horizonte.
    """
    log_y = np.log(y.values)
    filas = {}
    for h in horizontes:
        errores = []
        for t in range(n_entrenamiento, len(y) - h + 1):
            ajuste_t = ajuste.apply(log_y[:t])          # mismos parámetros, datos hasta t
            pred = np.exp(ajuste_t.forecast(h)[-1])
            errores.append(y.values[t + h - 1] - pred)
        errores = np.array(errores)
        filas[h] = {"RMSE": np.sqrt(np.mean(errores ** 2)),
                    "MAE": np.mean(np.abs(errores)),
                    "n": len(errores)}
    tabla = pd.DataFrame(filas).T.rename_axis("Horizonte")
    tabla["n"] = tabla["n"].astype(int)
    return tabla


def prediccion_ingenua_estacional(y_entrenamiento, fechas, s=4):
    """
    Referencia sencilla: cada trimestre se predice con el mismo trimestre del
    último año observado, repetido hacia delante.

    Devuelve una Series en USD con índice 'fechas'.
    """
    ultimo_anio = y_entrenamiento.values[-s:]
    valores = np.resize(ultimo_anio, len(fechas))
    return pd.Series(valores, index=fechas)
