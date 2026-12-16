"""Entrenamiento y uso de modelos de agrupamiento (clustering).

Reúne los modelos que se comparan en ``notebooks/03_modelamiento_segmentacion.ipynb``:
K-Means (modelo base y final), clustering jerárquico y mezcla gaussiana (GMM).

    >>> from src import clustering as cl
    >>> modelo = cl.entrenar_kmeans(X_escalado, k=cl.K_FINAL)
    >>> modelo = cl.ordenar_kmeans_por_tamano(modelo)   # grupo 0 = el más grande
    >>> segmentos = modelo.predict(X_escalado)
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

RANDOM_STATE = 42  # semilla fija para que los resultados sean reproducibles
K_FINAL = 4  # número de grupos elegido en el notebook 03


def entrenar_kmeans(
    X, k: int = K_FINAL, n_init: int = 10, random_state: int = RANDOM_STATE
) -> KMeans:
    """Entrena K-Means. ``n_init`` repite el entrenamiento con distintos centroides iniciales y conserva el mejor."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)


def entrenar_jerarquico(X, k: int = K_FINAL, metodo: str = "ward") -> AgglomerativeClustering:
    """Entrena clustering jerárquico aglomerativo. Las etiquetas quedan en ``modelo.labels_``.

    No tiene ``predict``: solo agrupa los clientes con los que se entrenó.
    """
    return AgglomerativeClustering(n_clusters=k, linkage=metodo).fit(X)


def entrenar_gmm(
    X, k: int = K_FINAL, n_init: int = 5, random_state: int = RANDOM_STATE
) -> GaussianMixture:
    """Entrena una mezcla gaussiana (cada grupo es una distribución normal multivariada)."""
    return GaussianMixture(
        n_components=k, covariance_type="full", n_init=n_init, random_state=random_state
    ).fit(X)


def ordenar_kmeans_por_tamano(modelo: KMeans) -> KMeans:
    """Renumera los grupos de mayor a menor tamaño (grupo 0 = el más grande).

    K-Means numera los grupos de forma arbitraria y esa numeración puede cambiar entre
    computadores. Al ordenarlos por tamaño la numeración es reproducible. Se reordenan también
    los centroides, de modo que ``modelo.predict()`` use exactamente la misma numeración que
    ``modelo.labels_``. Devuelve una copia; el modelo original no se modifica.
    """
    tamanos = np.bincount(modelo.labels_, minlength=modelo.n_clusters)
    orden = np.argsort(-tamanos, kind="stable")  # orden[nuevo] = etiqueta antigua
    nuevo = np.empty_like(orden)
    nuevo[orden] = np.arange(len(orden))  # nuevo[antigua] = etiqueta nueva

    copia = copy.deepcopy(modelo)
    copia.cluster_centers_ = modelo.cluster_centers_[orden]
    copia.labels_ = nuevo[modelo.labels_]
    return copia


def perfilar_grupos(
    df: pd.DataFrame, etiquetas, variables: list[str], estadistico: str = "median"
) -> pd.DataFrame:
    """Resume cada grupo con un estadístico (mediana por defecto) de las variables indicadas.

    Se usa con los datos limpios **sin escalar** para leer el perfil en unidades reales.
    La primera columna, ``clientes``, es el tamaño de cada grupo.
    """
    agrupado = df[variables].groupby(np.asarray(etiquetas))
    perfil = agrupado.agg(estadistico)
    perfil.insert(0, "clientes", agrupado.size())
    perfil.index.name = "grupo"
    return perfil
