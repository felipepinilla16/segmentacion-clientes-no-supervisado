"""Métricas, pruebas de estabilidad y comparaciones para evaluar agrupamientos (clustering).

En aprendizaje no supervisado no hay etiquetas reales con las cuales comparar, por lo que la calidad
se juzga con tres tipos de evidencia:

1. **Métricas internas**, que miran qué tan compactos y separados quedaron los grupos:
   silueta (más alta es mejor), Davies-Bouldin (más **baja** es mejor) y Calinski-Harabasz (más alta es mejor).
2. **Estabilidad**: si los grupos se repiten al cambiar la semilla, los clientes usados o las
   decisiones de preparación de los datos. Se mide con el índice de Rand ajustado (ARI) y con el
   índice de Jaccard por grupo.
3. **Comparación con datos sin estructura**: si los grupos son mejores que los que aparecen en datos
   donde se rompió la relación entre variables (prueba por permutación y estadístico de brecha o *gap*).

Estas funciones reproducen los cálculos explicados en ``notebooks/03_modelamiento_segmentacion.ipynb``.

    >>> from src import evaluation as ev
    >>> tabla = ev.evaluar_rango_k(X_escalado, k_min=2, k_max=10)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

RANDOM_STATE = 42


# ---------------------------------------------------------------------- métricas internas
def calcular_metricas(X, etiquetas) -> dict[str, float]:
    """Calcula las tres métricas internas para un agrupamiento ya hecho."""
    return {
        "silueta": silhouette_score(X, etiquetas),
        "davies_bouldin": davies_bouldin_score(X, etiquetas),
        "calinski_harabasz": calinski_harabasz_score(X, etiquetas),
    }


def evaluar_rango_k(
    X,
    k_min: int = 2,
    k_max: int = 10,
    n_init: int = 10,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Entrena K-Means para cada k y devuelve inercia y métricas (una fila por k).

    La inercia (suma de distancias al cuadrado al centroide) es la que se grafica en el método del codo.
    """
    filas = []
    for k in range(k_min, k_max + 1):
        modelo = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(X)
        filas.append({"k": k, "inercia": modelo.inertia_, **calcular_metricas(X, modelo.labels_)})
    return pd.DataFrame(filas).set_index("k")


def tamanos_grupos(etiquetas) -> pd.DataFrame:
    """Número y porcentaje de clientes en cada grupo."""
    conteo = pd.Series(np.asarray(etiquetas)).value_counts().sort_index()
    return pd.DataFrame({"clientes": conteo, "porcentaje": conteo / conteo.sum() * 100})


def silueta_por_grupo(X, etiquetas) -> pd.DataFrame:
    """Silueta promedio de cada grupo y porcentaje de clientes con silueta negativa.

    Una silueta negativa indica que el cliente está más cerca de otro grupo que del suyo.
    """
    etiquetas = np.asarray(etiquetas)
    valores = silhouette_samples(X, etiquetas)
    tabla = pd.DataFrame({"silueta": valores, "negativa": valores < 0}).groupby(etiquetas).agg(
        silueta_media=("silueta", "mean"), pct_negativa=("negativa", "mean")
    )
    tabla["pct_negativa"] *= 100
    return tabla


# ---------------------------------------------------------------------- comparación de algoritmos
def comparar_modelos(X, etiquetas_por_modelo: dict[str, np.ndarray]) -> pd.DataFrame:
    """Tabla comparativa de métricas y tamaños para varios algoritmos (una fila por modelo)."""
    filas = {}
    for nombre, etiquetas in etiquetas_por_modelo.items():
        porcentajes = pd.Series(np.asarray(etiquetas)).value_counts(normalize=True) * 100
        filas[nombre] = {
            **calcular_metricas(X, etiquetas),
            "grupo_menor_%": porcentajes.min(),
            "grupo_mayor_%": porcentajes.max(),
        }
    return pd.DataFrame(filas).T


def acuerdo_entre_modelos(etiquetas_por_modelo: dict[str, np.ndarray]) -> pd.DataFrame:
    """Matriz de Adjusted Rand Index (ARI) entre agrupamientos.

    ARI = 1 significa que dos agrupamientos son idénticos (aunque numeren distinto los grupos);
    ARI cercano a 0 significa que coinciden tanto como lo haría el azar.
    """
    nombres = list(etiquetas_por_modelo)
    matriz = pd.DataFrame(1.0, index=nombres, columns=nombres)
    for i, a in enumerate(nombres):
        for b in nombres[i + 1 :]:
            ari = adjusted_rand_score(etiquetas_por_modelo[a], etiquetas_por_modelo[b])
            matriz.loc[a, b] = matriz.loc[b, a] = ari
    return matriz


# ---------------------------------------------------------------------- estabilidad
def estabilidad_semillas(
    X, k: int, n_semillas: int = 10, n_init: int = 10, random_state: int = RANDOM_STATE
) -> dict[str, float]:
    """Repite K-Means con otras semillas y mide cuánto coincide con la solución de referencia (ARI)."""
    referencia = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(X)
    aris = [
        adjusted_rand_score(
            referencia,
            KMeans(n_clusters=k, n_init=n_init, random_state=random_state + 1 + s).fit_predict(X),
        )
        for s in range(n_semillas)
    ]
    return {"ari_medio": float(np.mean(aris)), "ari_minimo": float(np.min(aris))}


def estabilidad_remuestreo(
    X,
    k: int,
    n_repeticiones: int = 10,
    fraccion: float = 0.8,
    con_reemplazo: bool = False,
    n_init: int = 10,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Entrena con una muestra de los clientes, asigna a todos y mide coincidencia con el modelo completo (ARI).

    - ``con_reemplazo=False``: submuestras (por ejemplo, el 80 % de los clientes sin repetir).
    - ``con_reemplazo=True``: *bootstrap* (se sortean clientes con repetición; ``fraccion=1`` usa el
      mismo número de clientes que el original).
    """
    datos = np.asarray(X)
    referencia = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(datos).labels_
    azar = np.random.default_rng(random_state)
    aris = []
    for _ in range(n_repeticiones):
        indices = azar.choice(len(datos), size=int(fraccion * len(datos)), replace=con_reemplazo)
        modelo = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(datos[indices])
        aris.append(adjusted_rand_score(referencia, modelo.predict(datos)))
    return {"ari_medio": float(np.mean(aris)), "ari_minimo": float(np.min(aris))}


def jaccard_por_grupo(referencia, alternativa) -> np.ndarray:
    """Para cada grupo de la solución de referencia, el mayor índice de Jaccard con algún grupo de la alternativa.

    Jaccard = clientes en común / clientes en total entre los dos grupos. Vale 1 si el grupo se
    reproduce idéntico y baja a medida que el grupo se desarma. Mide la estabilidad **de cada
    grupo por separado**, a diferencia del ARI, que resume todo el agrupamiento en un número.
    """
    referencia, alternativa = np.asarray(referencia), np.asarray(alternativa)
    resultado = []
    for g in np.unique(referencia):
        en_g = referencia == g
        resultado.append(
            max((en_g & (alternativa == h)).sum() / (en_g | (alternativa == h)).sum() for h in np.unique(alternativa))
        )
    return np.array(resultado)


def robustez_por_grupo(referencia, alternativas: dict[str, np.ndarray]) -> pd.DataFrame:
    """Compara la solución de referencia con varias alternativas (otra preparación, otro algoritmo, etc.).

    Devuelve una fila por alternativa, con el Jaccard de cada grupo y el ARI global.
    """
    grupos = np.unique(referencia)
    filas = {}
    for nombre, etiquetas in alternativas.items():
        fila = dict(zip([f"grupo {g}" for g in grupos], jaccard_por_grupo(referencia, etiquetas)))
        fila["ARI global"] = adjusted_rand_score(referencia, etiquetas)
        filas[nombre] = fila
    return pd.DataFrame(filas).T


# ---------------------------------------------------------------------- comparación con datos sin estructura
def _permutar_columnas(datos: np.ndarray, azar: np.random.Generator) -> np.ndarray:
    """Mezcla cada columna por separado: conserva la distribución de cada variable pero rompe la relación entre ellas."""
    return np.column_stack([azar.permutation(datos[:, j]) for j in range(datos.shape[1])])


def estadistico_gap(
    X,
    k_min: int = 1,
    k_max: int = 8,
    n_referencias: int = 10,
    n_init: int = 3,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, int]:
    """Estadístico de brecha (*gap*) de Tibshirani, con datos de referencia obtenidos por permutación.

    Para cada k compara la dispersión interna de los grupos (inercia) en los datos reales con la que
    se obtiene en datos de referencia sin relación entre variables. Una brecha grande indica que los
    datos reales se agrupan mucho mejor que lo esperable sin estructura.

    Devuelve la tabla (``gap`` y su error ``error_s``) y el k sugerido por el criterio de Tibshirani:
    el menor k tal que ``gap(k) >= gap(k+1) - error_s(k+1)``.
    """
    datos = np.asarray(X)
    azar = np.random.default_rng(random_state)
    ks = list(range(k_min, k_max + 1))

    def log_inercias(matriz):
        return np.log([KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(matriz).inertia_ for k in ks])

    real = log_inercias(datos)
    nulas = np.array([log_inercias(_permutar_columnas(datos, azar)) for _ in range(n_referencias)])

    brecha = nulas.mean(axis=0) - real
    error = nulas.std(axis=0) * np.sqrt(1 + 1 / n_referencias)
    tabla = pd.DataFrame({"gap": brecha, "error_s": error}, index=pd.Index(ks, name="k"))

    sugerido = next((k for i, k in enumerate(ks[:-1]) if brecha[i] >= brecha[i + 1] - error[i + 1]), ks[-1])
    return tabla, sugerido


def silueta_con_datos_permutados(
    X, k: int, n_permutaciones: int = 30, n_init: int = 5, random_state: int = RANDOM_STATE
) -> dict:
    """Compara la silueta observada con la de datos donde se mezcló cada variable por separado.

    Si los grupos reflejaran solo la forma de cada variable por separado (por ejemplo, muchos ceros)
    y no relaciones entre variables, los datos mezclados darían una silueta parecida.

    Devuelve la silueta observada, las siluetas de los datos mezclados y un valor p empírico:
    la proporción de datos mezclados con silueta igual o mayor que la observada (con corrección +1).
    """
    datos = np.asarray(X)
    azar = np.random.default_rng(random_state)

    def silueta_de(matriz):
        etiquetas = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit_predict(matriz)
        return silhouette_score(matriz, etiquetas)

    observada = silueta_de(datos)
    nula = np.array([silueta_de(_permutar_columnas(datos, azar)) for _ in range(n_permutaciones)])
    return {
        "observada": float(observada),
        "nula": nula,
        "media_nula": float(nula.mean()),
        "maximo_nula": float(nula.max()),
        "p_valor": float((1 + (nula >= observada).sum()) / (n_permutaciones + 1)),
    }
