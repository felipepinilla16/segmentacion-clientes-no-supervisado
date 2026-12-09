"""Funciones de limpieza y transformación para la segmentación de clientes.

Este módulo reúne, como funciones reutilizables, los mismos pasos que se explican
bloque por bloque en ``notebooks/02_limpieza.ipynb``. Así, el notebook de modelamiento
y la aplicación de ``deployment/`` aplican exactamente el mismo preprocesamiento.

Flujo típico:

    >>> from src import preprocessing as pp
    >>> df_crudo = pp.cargar_datos("data/raw/cc_general.csv")
    >>> df_limpio, X_escalado, transformador = pp.preparar_datos(df_crudo)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import PowerTransformer

# Variables que entran al clustering (10 de las 17 originales).
# Se descartan las redundantes (colinealidad), `TENURE` (casi constante) y `CUST_ID` (identificador).
VARIABLES_MODELADO = [
    "BALANCE",
    "PURCHASES",
    "INSTALLMENTS_PURCHASES",
    "CASH_ADVANCE",
    "PURCHASES_FREQUENCY",
    "CASH_ADVANCE_FREQUENCY",
    "CREDIT_LIMIT",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "PRC_FULL_PAYMENT",
]

# Columna indicadora: 1 si `MINIMUM_PAYMENTS` venía vacío en el dato original.
COL_INDICADOR = "MINIMUM_PAYMENTS_NULO"


def cargar_datos(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV original y devuelve un DataFrame."""
    return pd.read_csv(ruta)


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige nulos e inconsistencias. No modifica el DataFrame recibido.

    Pasos:
        1. `CREDIT_LIMIT`: el único nulo se rellena con la mediana.
        2. `MINIMUM_PAYMENTS`: se crea un indicador de nulo; los nulos de clientes
           sin pagos (`PAYMENTS == 0`) se llenan con 0 y el resto con la mediana.
        3. `CASH_ADVANCE_FREQUENCY`: los valores mayores a 1 se acotan a 1.
    """
    df = df.copy()

    # 1. CREDIT_LIMIT
    df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(df["CREDIT_LIMIT"].median())

    # 2. MINIMUM_PAYMENTS
    nulo = df["MINIMUM_PAYMENTS"].isna()
    df[COL_INDICADOR] = nulo.astype(int)
    sin_pagos = nulo & (df["PAYMENTS"] == 0)
    mediana = df["MINIMUM_PAYMENTS"].median()  # se calcula antes de rellenar con ceros
    df.loc[sin_pagos, "MINIMUM_PAYMENTS"] = 0
    df.loc[nulo & ~sin_pagos, "MINIMUM_PAYMENTS"] = mediana

    # 3. CASH_ADVANCE_FREQUENCY
    df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)

    return df


def ajustar_transformador(
    df_limpio: pd.DataFrame, variables: list[str] = VARIABLES_MODELADO
) -> PowerTransformer:
    """Ajusta un PowerTransformer (Yeo-Johnson) que corrige la asimetría y estandariza."""
    transformador = PowerTransformer(method="yeo-johnson", standardize=True)
    transformador.fit(df_limpio[variables])
    return transformador


def transformar(
    df_limpio: pd.DataFrame,
    transformador: PowerTransformer,
    variables: list[str] = VARIABLES_MODELADO,
) -> pd.DataFrame:
    """Aplica el transformador ya ajustado y devuelve solo las variables del modelo."""
    valores = transformador.transform(df_limpio[variables])
    return pd.DataFrame(valores, columns=variables, index=df_limpio.index)


def preparar_datos(
    df_crudo: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, PowerTransformer]:
    """Ejecuta todo el flujo: limpieza, ajuste del transformador y transformación.

    Devuelve (datos limpios sin escalar, variables escaladas para el modelo, transformador).
    """
    df_limpio = limpiar_datos(df_crudo)
    transformador = ajustar_transformador(df_limpio)
    X_escalado = transformar(df_limpio, transformador)
    return df_limpio, X_escalado, transformador
