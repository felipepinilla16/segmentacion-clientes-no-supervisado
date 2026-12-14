"""Funciones para entrenar, comparar, guardar y usar modelos de agrupamiento."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture

ALGORITMOS = ("kmeans", "jerarquico", "gmm")


def crear_modelo(nombre, k, seed=42):
    """Crea un modelo sin entrenar.

    nombre: 'kmeans', 'jerarquico' (método Ward) o 'gmm' (Gaussian Mixture).
    k: número de grupos.
    """
    if nombre == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    if nombre == "jerarquico":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    if nombre == "gmm":
        return GaussianMixture(n_components=k, n_init=5, random_state=seed)
    raise ValueError(f"Algoritmo no válido: {nombre}. Opciones: {ALGORITMOS}")



def entrenar(nombre, X, k, seed=42):
    """Entrena un modelo y devuelve (modelo, etiquetas)."""
    modelo = crear_modelo(nombre, k, seed)
    etiquetas = modelo.fit_predict(X)
    return modelo, etiquetas


def comparar_algoritmos(X, k, algoritmos=ALGORITMOS, seed=42):
    """Entrena cada algoritmo con el mismo k y compara sus métricas en una tabla."""
    from src.evaluation import calcular_metricas

    filas = []
    for nombre in algoritmos:
        _, etiquetas = entrenar(nombre, X, k, seed)
        fila = {"algoritmo": nombre, "k": k}
        fila.update(calcular_metricas(X, etiquetas, seed=seed))
        fila["tamanos_grupos"] = pd.Series(etiquetas).value_counts().sort_index().tolist()
        filas.append(fila)
    return pd.DataFrame(filas)


def guardar_modelo(modelo, ruta="models/modelo_clustering.joblib"):
    """Guarda el modelo entrenado en un archivo."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(modelo, ruta)
    return ruta


def cargar_modelo(ruta="models/modelo_clustering.joblib"):
    """Carga un modelo guardado."""
    return joblib.load(ruta)


def asignar_segmento(modelo, X_nuevo):
    """Dice a qué grupo pertenece cada cliente nuevo.

    X_nuevo debe pasar por el MISMO preprocesamiento (limpieza + escalado
    con los parámetros guardados del entrenamiento) antes de llegar aquí.
    Sirve para K-Means y GMM. El método jerárquico no puede predecir clientes nuevos.
    """
    if not hasattr(modelo, "predict"):
        raise TypeError("Este modelo no puede asignar clientes nuevos (usa K-Means o GMM).")
    return modelo.predict(X_nuevo)
