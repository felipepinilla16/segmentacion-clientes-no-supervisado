# Datos del proyecto

## Fuente

- **Dataset:** [Credit Card Dataset for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata/data)
- **Archivo:** `raw/cc_general.csv`
- **Contenido:** resumen del comportamiento de uso de tarjeta de crédito de **8,950 clientes activos** (la ficha de Kaggle menciona los últimos 6 meses; ver nota 4). Cada fila es un cliente (identificado por `CUST_ID`) y cada columna es una variable de comportamiento financiero.
- **Dimensiones:** 8,950 filas × 18 columnas (1 identificador + 17 variables numéricas).
- **Variable objetivo:** ninguna. Es un problema de aprendizaje no supervisado.
- **Moneda:** el dataset no la especifica; los montos se tratan como unidades monetarias relativas.

## Organización de las carpetas

| Carpeta | Qué contiene | ¿Se modifica a mano? |
|---|---|---|
| `raw/` | Dataset original tal como se descargó | **No, nunca** |
| `processed/` | Datos limpios y escalados generados por `notebooks/02_limpieza.ipynb` | No, se regenera con el notebook |

## Diccionario de datos

Las descripciones se redactaron a partir de la documentación de Kaggle y de comprobaciones con los datos. **Pendiente para el equipo:** no fue posible leer el texto oficial de la ficha de datos de Kaggle al preparar este documento; conviene contrastar cada definición con la ficha original y corregir lo que difiera. Las aclaraciones propias están marcadas en las notas.

| Variable | Tipo | Descripción |
|---|---|---|
| `CUST_ID` | Texto | Identificador único del titular de la tarjeta. **No es una variable de comportamiento**: se excluye del modelado. |
| `BALANCE` | Monto | Saldo disponible en la cuenta para hacer compras. |
| `BALANCE_FREQUENCY` | Frecuencia (0–1) | Qué tan seguido se actualiza el saldo. 1 = con mucha frecuencia, 0 = casi nunca. |
| `PURCHASES` | Monto | Total comprado con la tarjeta. |
| `ONEOFF_PURCHASES` | Monto | Compras de pago único (en una sola cuota). Kaggle la describe como "máximo monto en una compra", pero en los datos se comporta como el total de compras de un solo pago (ver nota 1). |
| `INSTALLMENTS_PURCHASES` | Monto | Total comprado a cuotas. |
| `CASH_ADVANCE` | Monto | Total retirado como avance en efectivo. |
| `PURCHASES_FREQUENCY` | Frecuencia (0–1) | Qué tan seguido el cliente hace compras. |
| `ONEOFF_PURCHASES_FREQUENCY` | Frecuencia (0–1) | Qué tan seguido hace compras de pago único. |
| `PURCHASES_INSTALLMENTS_FREQUENCY` | Frecuencia (0–1) | Qué tan seguido hace compras a cuotas. |
| `CASH_ADVANCE_FREQUENCY` | Frecuencia (0–1) | Qué tan seguido usa avances en efectivo (ver nota 3). |
| `CASH_ADVANCE_TRX` | Conteo | Número de transacciones de avance en efectivo. |
| `PURCHASES_TRX` | Conteo | Número de transacciones de compra. |
| `CREDIT_LIMIT` | Monto | Límite de crédito de la tarjeta. |
| `PAYMENTS` | Monto | Total pagado por el cliente. |
| `MINIMUM_PAYMENTS` | Monto | Pago mínimo exigido; depende del saldo (ver nota 2). |
| `PRC_FULL_PAYMENT` | Proporción (0–1) | Porcentaje de ciclos en que el cliente pagó el saldo completo. |
| `TENURE` | Meses | Antigüedad del servicio de tarjeta (entre 6 y 12 meses). Es además el denominador de las frecuencias (ver nota 4). |

## Hallazgos de calidad de datos

Resultado de la exploración inicial (ver `notebooks/01_exploracion.ipynb`).

| Aspecto | Hallazgo | Decisión prevista (notebook 02) |
|---|---|---|
| Duplicados | 0 filas duplicadas; 8,950 `CUST_ID` únicos | Ninguna acción |
| Nulos en `CREDIT_LIMIT` | 1 registro (`C15349`) | Imputar con la mediana (aprendida en `fit`) |
| Nulos en `MINIMUM_PAYMENTS` | 313 registros (3.5 %). **240 de ellos tienen `PAYMENTS = 0`** | Estimar con una regresión sobre `BALANCE` (parámetros guardados) y crear un indicador de nulo solo para describir segmentos. **No** asignar 0: no pagar no implica que el mínimo exigido sea cero |
| Frecuencias fuera de rango | 8 filas con `CASH_ADVANCE_FREQUENCY` > 1 (máximo 1.5) | **No se modifican** (ver nota 3); el efecto de recortar se mide en el notebook 03 |
| `PURCHASES` inconsistente | 19 filas donde `PURCHASES` ≠ `ONEOFF_PURCHASES` + `INSTALLMENTS_PURCHASES` | Documentar; impacto mínimo (0.2 % de las filas) |
| `PURCHASES` vs `PURCHASES_TRX` | 6 filas inconsistentes (3 con monto 0 y transacciones > 0, y 3 al contrario) | Documentar |
| Saldo sobre el límite | 227 clientes con `BALANCE` > `CREDIT_LIMIT` | Se considera sobregiro plausible; no es error |
| Asimetría | 13 de 17 variables con asimetría positiva mayor a 1 (hasta 13.6) | Transformación logarítmica o `PowerTransformer` (comparar ambas) |
| Atípicos | Muy frecuentes, corresponden a clientes reales de alto volumen | **No eliminar**; transformar con Yeo-Johnson |
| Colinealidad | `PURCHASES`–`ONEOFF_PURCHASES` 0.92; `PURCHASES_FREQUENCY`–`PURCHASES_INSTALLMENTS_FREQUENCY` 0.86; `CASH_ADVANCE_FREQUENCY`–`CASH_ADVANCE_TRX` 0.80 | Selección de 10 variables como propuesta, evaluada contra 17, 16, 9 y PCA en el notebook 03 |
| `TENURE` | 84.7 % de los clientes tiene 12 meses | Poco discriminante: excluir del clustering y usar solo para perfilar |

### Notas

1. **`ONEOFF_PURCHASES`:** si fuera el "máximo en una compra", casi nunca coincidiría con `PURCHASES` − `INSTALLMENTS_PURCHASES`. Sin embargo, `PURCHASES ≈ ONEOFF_PURCHASES + INSTALLMENTS_PURCHASES` se cumple en 8,931 de 8,950 filas, así que se interpreta como el total de compras de un solo pago.
2. **`MINIMUM_PAYMENTS`:** en 2,365 de los 8,637 clientes con dato (27.4 %) el mínimo supera a `PAYMENTS`, así que **no** es el menor pago realizado. Se comporta como el pago mínimo **exigido**: depende del saldo (correlación de Spearman de 0.90 con `BALANCE`). Los nulos corresponden sobre todo a clientes que no pagaron (240 de 313), pero un cliente que no pagó tenía un mínimo que cubrir; por eso se **estima** en lugar de asignar 0.
3. **`CASH_ADVANCE_FREQUENCY` > 1:** son 8 filas (máximo 1.5). En todas la frecuencia multiplicada por `TENURE` da entre 7 y 12 eventos; nunca supera el número de avances (`CASH_ADVANCE_TRX`) y es cero solo cuando no hay avances. Es coherente con una tasa de eventos por mes, no se puede declarar error y no se modifica. Recortar o no a 1 no cambia ningún cliente de segmento.
4. **Ventana de observación y `TENURE`:** las cuatro frecuencias de compras y avances son múltiplos exactos de `1 / TENURE` en el 100 % de los casos (con una ventana fija de 6 meses solo entre 68 % y 75 %). Es decir, se calculan sobre los meses de cada cliente, de 6 a 12. `BALANCE_FREQUENCY` no cumple esta regla. *(Una versión anterior de este documento afirmaba lo contrario; se corrigió.)*
