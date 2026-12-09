# Datos del proyecto

## Fuente

- **Dataset:** [Credit Card Dataset for Clustering (Kaggle)](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata/data)
- **Archivo:** `raw/cc_general.csv`
- **Contenido:** resumen del comportamiento de uso de tarjeta de crédito de **8,950 clientes activos** durante los últimos 6 meses. Cada fila es un cliente (identificado por `CUST_ID`) y cada columna es una variable de comportamiento financiero.
- **Dimensiones:** 8,950 filas × 18 columnas (1 identificador + 17 variables numéricas).
- **Variable objetivo:** ninguna. Es un problema de aprendizaje no supervisado.
- **Moneda:** el dataset no la especifica; los montos se tratan como unidades monetarias relativas.

## Organización de las carpetas

| Carpeta | Qué contiene | ¿Se modifica a mano? |
|---|---|---|
| `raw/` | Dataset original tal como se descargó | **No, nunca** |
| `processed/` | Datos limpios y escalados generados por `notebooks/02_limpieza.ipynb` | No, se regenera con el notebook |

## Diccionario de datos

Las descripciones siguen la documentación de Kaggle, con aclaraciones propias cuando los datos muestran un comportamiento distinto al descrito.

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
| `MINIMUM_PAYMENTS` | Monto | Pago mínimo registrado para el cliente (ver nota 2). |
| `PRC_FULL_PAYMENT` | Proporción (0–1) | Porcentaje de ciclos en que el cliente pagó el saldo completo. |
| `TENURE` | Meses | Antigüedad del servicio de tarjeta (entre 6 y 12 meses). **No es la ventana de observación** de 6 meses. |

## Hallazgos de calidad de datos

Resultado de la exploración inicial (ver `notebooks/01_exploracion.ipynb`).

| Aspecto | Hallazgo | Decisión prevista (notebook 02) |
|---|---|---|
| Duplicados | 0 filas duplicadas; 8,950 `CUST_ID` únicos | Ninguna acción |
| Nulos en `CREDIT_LIMIT` | 1 registro (`C15349`) | Imputar con la mediana o eliminar el registro |
| Nulos en `MINIMUM_PAYMENTS` | 313 registros (3.5 %). **240 de ellos tienen `PAYMENTS = 0`** | Los 240 son nulos estructurales (no pagaron, no hay pago mínimo); los 73 restantes son faltantes reales. Imputar y crear un indicador de nulo |
| Frecuencias fuera de rango | 8 filas con `CASH_ADVANCE_FREQUENCY` > 1 (máximo 1.5) | Acotar a 1 o revisar |
| `PURCHASES` inconsistente | 19 filas donde `PURCHASES` ≠ `ONEOFF_PURCHASES` + `INSTALLMENTS_PURCHASES` | Documentar; impacto mínimo (0.2 % de las filas) |
| `PURCHASES` vs `PURCHASES_TRX` | 6 filas inconsistentes (3 con monto 0 y transacciones > 0, y 3 al contrario) | Documentar |
| Saldo sobre el límite | 227 clientes con `BALANCE` > `CREDIT_LIMIT` | Se considera sobregiro plausible; no es error |
| Asimetría | 13 de 17 variables con asimetría positiva mayor a 1 (hasta 13.6) | Transformación logarítmica o `PowerTransformer` (comparar ambas) |
| Atípicos | Muy frecuentes, corresponden a clientes reales de alto volumen | **No eliminar**; transformar o escalar de forma robusta |
| Colinealidad | `PURCHASES`–`ONEOFF_PURCHASES` 0.92; `PURCHASES_FREQUENCY`–`PURCHASES_INSTALLMENTS_FREQUENCY` 0.86; `CASH_ADVANCE_FREQUENCY`–`CASH_ADVANCE_TRX` 0.80 | Seleccionar variables o aplicar PCA |
| `TENURE` | 84.7 % de los clientes tiene 12 meses | Poco discriminante: excluir del clustering y usar solo para perfilar |

### Notas

1. **`ONEOFF_PURCHASES`:** si fuera el "máximo en una compra", casi nunca coincidiría con `PURCHASES` − `INSTALLMENTS_PURCHASES`. Sin embargo, `PURCHASES ≈ ONEOFF_PURCHASES + INSTALLMENTS_PURCHASES` se cumple en 8,931 de 8,950 filas, así que se interpreta como el total de compras de un solo pago.
2. **`MINIMUM_PAYMENTS`:** el nulo no significa "dato perdido" en la mayoría de los casos. Significa que el cliente no realizó pagos en el período.
3. **`CASH_ADVANCE_FREQUENCY`:** es la única frecuencia con valores superiores a 1, lo que sugiere un error de cálculo en la fuente.
