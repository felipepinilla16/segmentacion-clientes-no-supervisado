"""Funciones para medir qué tan buenos son los grupos (clusters).

Todas reciben X: los datos YA limpios y escalados (DataFrame o arreglo de NumPy).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.clustering import crear_modelo


def calcular_metricas(X, etiquetas, muestra_silueta=None, seed=42):
    """Calcula las 3 medidas internas de calidad de un agrupamiento.

    - silueta: entre -1 y 1. Más ALTA es mejor (grupos bien separados).
    - davies_bouldin: más BAJA es mejor (grupos compactos y lejanos entre sí).
    - calinski_harabasz: más ALTA es mejor (grupos densos y bien separados).

    muestra_silueta: si se da un número (ej. 5000), la silueta se calcula con
    una muestra de ese tamaño para ir más rápido.
    """
    return {
        "silueta": silhouette_score(
            X, etiquetas, sample_size=muestra_silueta, random_state=seed
        ),
        "davies_bouldin": davies_bouldin_score(X, etiquetas),
        "calinski_harabasz": calinski_harabasz_score(X, etiquetas),
    }


def evaluar_rango_k(X, nombre_algoritmo="kmeans", rango_k=range(2, 11), seed=42):
    """Prueba varios valores de k y devuelve una tabla con las métricas.

    Si el algoritmo es K-Means, también guarda la inercia (para el método del codo).
    """
    filas = []
    for k in rango_k:
        modelo = crear_modelo(nombre_algoritmo, k, seed)
        etiquetas = modelo.fit_predict(X)
        fila = {"algoritmo": nombre_algoritmo, "k": k}
        fila.update(calcular_metricas(X, etiquetas, seed=seed))
        if hasattr(modelo, "inertia_"):
            fila["inercia"] = modelo.inertia_
        filas.append(fila)
    return pd.DataFrame(filas)


def estabilidad_remuestreo(
    X, nombre_algoritmo, k, n_rep=30, fraccion=0.8, seed=42
):
    """Mide qué tan estables son los grupos usando remuestreo y el ARI.

    Pasos:
      1. Se ajusta el modelo con TODOS los datos (grupos de referencia).
      2. Se repite n_rep veces: se toma una muestra al azar (ej. 80%), se ajusta
         el modelo y se compara con los grupos de referencia usando el ARI.

    ARI (índice de Rand ajustado): 1 = grupos idénticos, 0 = grupos al azar.
    Si el ARI promedio es alto (por ejemplo > 0.8), los grupos son estables.

    Devuelve un arreglo con n_rep valores de ARI.
    """
    X = np.asarray(X)
    rng = np.random.default_rng(seed)
    referencia = crear_modelo(nombre_algoritmo, k, seed).fit_predict(X)

    n = X.shape[0]
    tam = int(n * fraccion)
    resultados = []
    for i in range(n_rep):
        idx = rng.choice(n, size=tam, replace=False)
        modelo = crear_modelo(nombre_algoritmo, k, seed + i + 1)
        etiquetas_muestra = modelo.fit_predict(X[idx])
        resultados.append(adjusted_rand_score(referencia[idx], etiquetas_muestra))
    return np.array(resultados)


def estabilidad_semillas(X, nombre_algoritmo, k, n_rep=20, seed=42):
    """Mide si el resultado depende del punto de partida (semilla) del algoritmo.

    Se entrena n_rep veces con semillas distintas y se compara cada resultado
    con el primero usando el ARI. Si todos dan ARI cercano a 1, el resultado
    NO depende de la inicialización.
    """
    X = np.asarray(X)
    base = crear_modelo(nombre_algoritmo, k, seed).fit_predict(X)
    resultados = []
    for i in range(1, n_rep):
        et = crear_modelo(nombre_algoritmo, k, seed + i).fit_predict(X)
        resultados.append(adjusted_rand_score(base, et))
    return np.array(resultados)


def resumen_estabilidad(valores_ari):
    """Resume una lista de ARI en promedio, desviación, mínimo y máximo."""
    v = np.asarray(valores_ari)
    return {
        "ari_promedio": float(v.mean()),
        "ari_desviacion": float(v.std()),
        "ari_minimo": float(v.min()),
        "ari_maximo": float(v.max()),
    }
