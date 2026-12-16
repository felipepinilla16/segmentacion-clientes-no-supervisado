"""Preprocesamiento de los datos de tarjetas de crédito.

La clase :class:`PreprocesadorClientes` sigue el esquema ``fit`` / ``transform`` de scikit-learn:

- ``fit`` **aprende** de los datos de entrenamiento todos los parámetros que se necesitan
  (medianas, coeficientes de la imputación y parámetros de la transformación).
- ``transform`` **aplica** esos parámetros ya aprendidos, sin recalcular nada.

Así, un cliente nuevo se prepara exactamente igual que los clientes con los que se entrenó el modelo.
Si los parámetros se recalcularan con cada lote de datos, dos clientes idénticos podrían recibir
valores distintos según el lote en que lleguen.

Las decisiones de limpieza (con su evidencia) se explican en ``notebooks/02_limpieza.ipynb`` y se
ponen a prueba en ``notebooks/03_modelamiento_segmentacion.ipynb`` (sección 1).

Ejemplo:

    >>> from src import preprocessing as pp
    >>> df_crudo = pp.cargar_datos("data/raw/cc_general.csv")
    >>> df_limpio, X_escalado, preprocesador = pp.preparar_datos(df_crudo)
    >>> X_nuevos = preprocesador.transform(df_clientes_nuevos)   # usa los parámetros ya aprendidos
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
)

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
# No entra al modelo; se usa para describir los grupos.
COL_INDICADOR = "MINIMUM_PAYMENTS_NULO"

RANDOM_STATE = 42

# Alternativas disponibles (la primera de cada lista es la usada en el proyecto).
IMPUTACIONES = ("regresion", "cero_mediana", "mediana", "cero")
TRANSFORMACIONES = ("yeo-johnson", "log", "cuantil", "estandar")


def cargar_datos(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV original y devuelve un DataFrame."""
    return pd.read_csv(ruta)


class PreprocesadorClientes:
    """Limpia, transforma y estandariza los datos de clientes con parámetros aprendidos en ``fit``.

    Parámetros
    ----------
    variables : lista de columnas que entran al modelo (por defecto, ``VARIABLES_MODELADO``).
    imputacion_pago_minimo : cómo rellenar los nulos de ``MINIMUM_PAYMENTS``:

        - ``"regresion"`` (**la usada**): se estima a partir del saldo. El pago mínimo crece con el
          saldo (correlación de Spearman de 0.90), así que se ajusta
          ``log(1 + pago_mínimo) = a + b · log(1 + saldo)`` con los clientes que sí tienen el dato.
        - ``"cero_mediana"``: 0 si ``PAYMENTS = 0`` y la mediana en los demás casos (primera versión).
        - ``"mediana"``: la mediana para todos.
        - ``"cero"``: 0 para todos.

        Las tres últimas existen para medir cuánto cambian los grupos según esta decisión.
    acotar_frecuencia : si es ``True``, limita ``CASH_ADVANCE_FREQUENCY`` a un máximo de 1.
        Por defecto **no** se modifica: sin la definición oficial de la variable, un valor mayor a 1
        no se puede declarar error (ver ``notebooks/02_limpieza.ipynb``).
    transformacion : ``"yeo-johnson"`` (la usada), ``"log"`` (log(1 + x) y estandarizar),
        ``"cuantil"`` (a distribución normal) o ``"estandar"`` (solo estandarizar).
    """

    def __init__(
        self,
        variables: list[str] | None = None,
        imputacion_pago_minimo: str = "regresion",
        acotar_frecuencia: bool = False,
        transformacion: str = "yeo-johnson",
    ):
        if imputacion_pago_minimo not in IMPUTACIONES:
            raise ValueError(f"imputacion_pago_minimo debe ser una de {IMPUTACIONES}")
        if transformacion not in TRANSFORMACIONES:
            raise ValueError(f"transformacion debe ser una de {TRANSFORMACIONES}")
        self.variables = list(variables) if variables is not None else list(VARIABLES_MODELADO)
        self.imputacion_pago_minimo = imputacion_pago_minimo
        self.acotar_frecuencia = acotar_frecuencia
        self.transformacion = transformacion

    # ------------------------------------------------------------------ aprendizaje
    def fit(self, df_crudo: pd.DataFrame) -> "PreprocesadorClientes":
        """Aprende los parámetros a partir de los datos de entrenamiento."""
        pago_minimo = df_crudo["MINIMUM_PAYMENTS"]
        observado = pago_minimo.notna()

        self.mediana_limite_ = float(df_crudo["CREDIT_LIMIT"].median())
        self.mediana_pago_minimo_ = float(pago_minimo[observado].median())

        pendiente, intercepto = np.polyfit(
            np.log1p(df_crudo.loc[observado, "BALANCE"]), np.log1p(pago_minimo[observado]), deg=1
        )
        self.pendiente_pago_minimo_ = float(pendiente)
        self.intercepto_pago_minimo_ = float(intercepto)

        limpio = self.limpiar(df_crudo)
        self.transformador_ = self._nuevo_transformador().fit(limpio[self.variables])
        return self

    def _nuevo_transformador(self):
        if self.transformacion == "yeo-johnson":
            return PowerTransformer(method="yeo-johnson", standardize=True)
        if self.transformacion == "log":
            return make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
        if self.transformacion == "cuantil":
            return QuantileTransformer(
                output_distribution="normal", n_quantiles=1000, random_state=RANDOM_STATE
            )
        return StandardScaler()

    # ------------------------------------------------------------------ aplicación
    def limpiar(self, df_crudo: pd.DataFrame) -> pd.DataFrame:
        """Corrige nulos con los parámetros aprendidos. Devuelve una copia con todas las columnas.

        Agrega la columna ``MINIMUM_PAYMENTS_NULO`` (1 si el dato venía vacío).
        """
        if not hasattr(self, "mediana_limite_"):
            raise RuntimeError("Primero hay que ejecutar fit() con los datos de entrenamiento.")

        df = df_crudo.copy()
        df["CREDIT_LIMIT"] = df["CREDIT_LIMIT"].fillna(self.mediana_limite_)

        nulo = df["MINIMUM_PAYMENTS"].isna()
        df[COL_INDICADOR] = nulo.astype(int)

        if self.imputacion_pago_minimo == "regresion":
            estimado = np.expm1(
                self.intercepto_pago_minimo_ + self.pendiente_pago_minimo_ * np.log1p(df.loc[nulo, "BALANCE"])
            )
            df.loc[nulo, "MINIMUM_PAYMENTS"] = estimado.clip(lower=0)
        elif self.imputacion_pago_minimo == "cero_mediana":
            sin_pagos = nulo & (df["PAYMENTS"] == 0)
            df.loc[sin_pagos, "MINIMUM_PAYMENTS"] = 0
            df.loc[nulo & ~sin_pagos, "MINIMUM_PAYMENTS"] = self.mediana_pago_minimo_
        elif self.imputacion_pago_minimo == "mediana":
            df.loc[nulo, "MINIMUM_PAYMENTS"] = self.mediana_pago_minimo_
        else:  # "cero"
            df.loc[nulo, "MINIMUM_PAYMENTS"] = 0

        if self.acotar_frecuencia:
            df["CASH_ADVANCE_FREQUENCY"] = df["CASH_ADVANCE_FREQUENCY"].clip(upper=1)

        return df

    def transform(self, df_crudo: pd.DataFrame) -> pd.DataFrame:
        """Limpia y transforma datos (nuevos o de entrenamiento) con los parámetros ya aprendidos."""
        if not hasattr(self, "transformador_"):
            raise RuntimeError("Primero hay que ejecutar fit() con los datos de entrenamiento.")
        limpio = self.limpiar(df_crudo)
        valores = self.transformador_.transform(limpio[self.variables])
        return pd.DataFrame(valores, columns=self.variables, index=df_crudo.index)

    def fit_transform(self, df_crudo: pd.DataFrame) -> pd.DataFrame:
        """Equivale a ``fit(df).transform(df)``."""
        return self.fit(df_crudo).transform(df_crudo)

    @property
    def parametros_(self) -> dict[str, float]:
        """Parámetros aprendidos de la limpieza, para mostrarlos o guardarlos."""
        return {
            "mediana_credit_limit": self.mediana_limite_,
            "mediana_minimum_payments": self.mediana_pago_minimo_,
            "intercepto_log_pago_minimo": self.intercepto_pago_minimo_,
            "pendiente_log_pago_minimo": self.pendiente_pago_minimo_,
        }


def preparar_datos(
    df_crudo: pd.DataFrame, **opciones
) -> tuple[pd.DataFrame, pd.DataFrame, PreprocesadorClientes]:
    """Ajusta un preprocesador con ``df_crudo`` y devuelve (datos limpios, variables escaladas, preprocesador).

    ``opciones`` se pasan a :class:`PreprocesadorClientes`.
    """
    preprocesador = PreprocesadorClientes(**opciones)
    X_escalado = preprocesador.fit_transform(df_crudo)
    return preprocesador.limpiar(df_crudo), X_escalado, preprocesador
