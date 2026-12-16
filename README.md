# LucasVirzi-Estudio-de-Pairs-trading-entre-activos-financieros
pairs-trading, cointegration, time-series, machine-learning, python, finance

Análisis de una estrategia de **pairs trading** (trading de pares) sobre acciones reales, usando estacionariedad, cointegración y modelos de clasificación de machine learning para decidir cuándo comprar o vender.

## Descripción

El pairs trading es una estrategia de reversión a la media: se buscan dos activos con un vínculo económico cuyos precios se mueven juntos en el largo plazo. Cuando la distancia entre ellos (el *spread*) se aleja de lo habitual, se vende el activo relativamente caro y se compra el relativamente barato, apostando a que la distancia vuelva a su valor normal.

El proyecto recorre todo el proceso:

1. **Teoría:** estacionariedad, orden de integración, test de Dickey-Fuller Aumentado (ADF) y cointegración con el método de Engle-Granger.
2. **Selección de pares:** búsqueda de pares cointegrados entre acciones de un mismo sector, con una matriz de p-values.
3. **Estrategia con z-score:** cálculo del hedge ratio, del spread y de su z-score móvil, y señales de compra y venta.
4. **Modelos de clasificación:** regresión logística y red neuronal que predicen la dirección del spread, comparadas contra referencias simples.
5. **Backtest:** simulación de la ganancia de cada estrategia en un período de prueba que los modelos no vieron.

## Datos

Precios diarios ajustados de Yahoo Finance, obtenidos con la librería `yfinance`, desde enero de 2023.

| Par | Sector |
| ExxonMobil (XOM) / Chevron (CVX) | Petroleras |
| Goldman Sachs (GS) / Morgan Stanley (MS) | Bancos de inversión |
| Kinder Morgan (KMI) / Williams Companies (WMB) | Gasoductos |
| Banco Galicia (GGAL) / Banco Macro (BMA) | Bancos argentinos (contraejemplo) |

El análisis completo se hace sobre **XOM / CVX**, el par con menor p-value de cointegración.

## Metodología

- **Sin fuga de información:** el hedge ratio se estima solo con el período de entrenamiento, y el z-score usa una media y un desvío móviles de 60 días.
- **División temporal:** entrenamiento, validación y prueba en orden cronológico, con una purga de 10 días entre períodos para que ningún objetivo use precios del período siguiente.
- **Variable objetivo:** dirección del spread a 10 días.
- **Regresión logística:** regularización elegida con validación *walk-forward* (`TimeSeriesSplit`).
- **Red neuronal:** red chica con dropout, regularización L2 y early stopping para limitar el sobreajuste.
- **Operación con umbral:** los modelos solo operan cuando la probabilidad predicha supera 0,55 o es menor a 0,45.
- **Referencias:** predecir siempre la clase más frecuente y la regla del z-score.

## Resultados

En el período de prueba (octubre 2025 a diciembre 2026), **ninguna estrategia resultó rentable**:

| Estrategia | Ganancia acumulada aproximada (USD por unidad de spread) |
|---|---|
| Regla z-score | −3 |
| Red neuronal | −15 |
| Regresión logística | −16 |
| Clase mayoritaria | −20 |

La regla simple del z-score fue la de mejor desempeño, y los modelos de machine learning no lograron superarla.

## Aprendizajes

- **La fuga de información infla los resultados.** En una primera versión, el hedge ratio se estimaba con toda la serie y la regla del z-score ganaba 50,5 USD. Al corregirlo, la ganancia pasó a ser prácticamente nula.
- **Predecir un solo día es casi azar.** Los modelos que predecían la dirección del spread al día siguiente acertaban menos del 50 % de las veces.
- **Un resultado frágil no es un patrón real.** La red neuronal llegó a ganar unos 30 USD operando todos los días, pero al exigirle un mínimo de seguridad pasó a perder. Un resultado tan sensible a un cambio menor indica que se debía al azar.
- **La cointegración puede no sostenerse en el tiempo.** Una relación detectada en el pasado no garantiza que se mantenga en el futuro.

En síntesis, el análisis de correlación y cointegración no resultó una forma fácil de ganar dinero especulando, pero sigue siendo una herramienta fundamental para **manejar el riesgo** de una cartera (diversificación) y para **cubrirse** frente a los movimientos de un sector mediante el hedge ratio.

## Cómo ejecutarlo

1. Abrir el notebook `Estudio_de_Pairs_trading_entre_activos_financieros.ipynb` en [Google Colab](https://colab.research.google.com/).
2. Ejecutar todas las celdas en orden. Las librerías necesarias ya vienen instaladas en Colab; para correrlo localmente:

```bash
pip install numpy pandas matplotlib seaborn statsmodels yfinance scikit-learn tensorflow
```

Como los datos se descargan al momento de correrlo, los resultados pueden variar levemente según la fecha.

## Tecnologías

Python · pandas · NumPy · statsmodels · scikit-learn · TensorFlow/Keras · matplotlib · seaborn · yfinance

## Referencias

- Proyecto basado en [Pairs Trading With Python](https://github.com/KidQuant/Pairs-Trading-With-Python), de KidQuant.
- Engle, R. F. y Granger, C. W. J. (1987). *Co-integration and Error Correction: Representation, Estimation, and Testing*. Econometrica.
