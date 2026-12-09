# Transformación de la serie · Tarea Series Temporales

Beneficios trimestrales por acción (EPS) de Coca-Cola, 1T 1983 – 3T 2009.

## 1. Resumen

| Paso | Qué hacemos | Para qué |
|---|---|---|
| 1 | **Logaritmo** | Que las oscilaciones tengan siempre el mismo tamaño |
| 2 | **Una diferencia regular** (cada trimestre menos el anterior) | Quitar la tendencia creciente |
| 3 | **Una diferencia estacional** (cada trimestre menos el mismo del año anterior) | Quitar el patrón que se repite cada año |

```python
z = transformar(y)     # equivale a np.log(y).diff().diff(4).dropna()
```

## 2. Por qué hay que transformar

Los modelos ARIMA/SARIMA solo funcionan con series **estacionarias**: series cuya media y variabilidad no cambian con el tiempo y que no repiten un patrón fijo cada año. Si la serie no lo es, primero hay que transformarla.

## 3. Nuestra serie antes de transformar

A simple vista ya se ve que no es estacionaria:

- **Crece mucho.** El EPS pasa de 0,04 USD en 1983 a valores de entre 0,6 y 0,9 USD en 2009.
- **Los altibajos crecen con ella.** La diferencia entre el mejor y el peor trimestre de un año era de 0,02 USD en 1984 y de 0,43 USD en 2008, más de 20 veces mayor.
- **La ACF baja muy despacio** (0,89 en el retardo 1 y todavía 0,51 en el 16) y tiene picos en 4, 8, 12 y 16: hay tendencia y estacionalidad trimestral.
- **El ADF lo confirma:** p-valor = 0,99. No se puede rechazar que sea no estacionaria.

## 4. Por qué cada paso

**Logaritmo, porque los altibajos crecen con el nivel.** El logaritmo convierte los cambios en porcentajes, así que una subida del 10 % pesa igual en 1984 que en 2008. En nuestros datos funciona: si diferenciamos sin logaritmo, la variabilidad de la segunda mitad de la serie es **3,2 veces** la de la primera. Con logaritmo, las dos mitades quedan prácticamente iguales (0,23 frente a 0,24).

**Diferencia regular, porque hay tendencia.** Después del logaritmo la serie sigue subiendo (ACF de 0,94 en el retardo 1; ADF con p = 0,13, todavía no estacionaria). Al restar cada trimestre menos el anterior nos quedamos con el crecimiento trimestral, que ya no tiene tendencia.

**Diferencia estacional, porque el patrón anual sigue ahí.** Tras la diferencia regular, la ACF todavía tiene barras muy altas en los retardos 4, 8, 12 y 16 (0,85; 0,83; 0,76; 0,73): cada trimestre se parece muchísimo al mismo trimestre de años anteriores. Al comparar cada trimestre con el del año anterior, el patrón desaparece.

> El ADF por sí solo ya daba p < 0,05 tras la diferencia regular (p = 0,01). Aun así, la diferencia estacional hace falta: el ADF no detecta bien la estacionalidad, y la ACF muestra claramente que seguía ahí.

> Los contrastes de clase lo confirman: `ndiffs` (ADF) da d = 1 y `nsdiffs` (OCSB) da D = 1 sobre log(y), como se comprueba en el notebook del modelo B.

## 5. Después de transformar

| | Serie original | Serie transformada (`z`) |
|---|---|---|
| Gráfico | Sube y los altibajos crecen | Oscila alrededor de 0, sin tendencia |
| ACF retardo 1 | 0,89 | −0,45 |
| ACF retardos 8 / 12 / 16 | 0,73 / 0,61 / 0,51 | 0,17 / −0,13 / 0,03 |
| ADF (p-valor) | 0,99 → no estacionaria | **0,00005 → estacionaria** |

En la ACF de `z` solo destacan los retardos 1, 4 y 5, y desde el 6 todo queda dentro de la banda. La tendencia y la estacionalidad han desaparecido, y el ADF confirma que la serie ya es estacionaria.

Con una diferencia de cada tipo es suficiente, y los modelos estimados lo confirman. Según el Tema 3, si un parámetro MA estimado sale cercano a −1, la serie está sobrediferenciada: la diferencia sobrante crea una raíz unitaria en la parte MA. Aquí los MA estimados (θ = −0,41 y Θ = −0,82 en el modelo A; Θ = −0,82 en el modelo B) quedan lejos de −1: no hay sobrediferenciación, así que una diferencia de cada tipo es lo justo.

## 6. Cómo se usa en los modelos

- **Identificar** (ACF/PACF, ADF): sobre `z = transformar(y)`.
- **Estimar:** sobre `np.log(y)`, dejando que `SARIMAX` haga las diferencias con `d = 1` y `D = 1`.
- **Predecir:** las predicciones salen en logaritmos y se pasan a USD con `np.exp()`.
