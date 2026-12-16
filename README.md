# Segmentación de Clientes mediante Aprendizaje No Supervisado

Proyecto académico de analítica de datos para la carrera de Ingeniería de Sistemas. Su objetivo es identificar grupos o perfiles de clientes de tarjetas de crédito a partir de su comportamiento financiero, utilizando técnicas de aprendizaje no supervisado sobre **8,950 registros** con **17 variables numéricas** y sin variable objetivo previa.

## Estado del proyecto

| Etapa | Entregable | Estado |
|---|---|---|
| Documentación de los datos | `data/README.md` | Listo |
| Exploración (EDA) | `notebooks/01_exploracion.ipynb` | Listo |
| Limpieza y preprocesamiento | `notebooks/02_limpieza.ipynb` y `src/preprocessing.py` | Listo |
| Modelamiento y evaluación | `notebooks/03_modelamiento_segmentacion.ipynb`, `src/clustering.py` y `src/evaluation.py` | Listo |
| Perfilamiento de segmentos | `notebooks/04_perfilamiento_segmentos.ipynb` | Listo |
| Prototipo de visualización | `deployment/app.py` (ejecutar con `streamlit run deployment/app.py`) | Listo |
| Presentación | `presentation/Segmentacion_clientes.pdf` | Listo |

## Enfoque metodológico

Al tratarse de un problema no supervisado, no se emplean etiquetas conocidas ni métricas de clasificación o regresión supervisada. Una idea atraviesa todo el flujo: **cada decisión de preparación se pone a prueba con los datos** en lugar de darse por buena.

- **Análisis exploratorio de datos (EDA):** revisión de tipos de variables, valores faltantes, estadísticos descriptivos, asimetría, atípicos y correlaciones. También se comprueban con los datos las definiciones de variables dudosas (por ejemplo, las frecuencias se calculan sobre los meses de cada cliente).
- **Preprocesamiento y limpieza** (clase `PreprocesadorClientes` con `fit` / `transform`, que **guarda los parámetros aprendidos** para tratar igual a clientes nuevos):
  - `MINIMUM_PAYMENTS` se comporta como el pago mínimo *exigido* y depende del saldo, así que los 313 nulos se **estiman con una regresión sobre el saldo** (no se asigna 0, porque no pagar no significa que el mínimo sea cero). La columna indicadora `MINIMUM_PAYMENTS_NULO` se conserva solo para describir segmentos.
  - `CASH_ADVANCE_FREQUENCY` mayor a 1 (8 filas) **no se modifica**: es coherente con una tasa de eventos por mes y no hay una definición oficial que diga lo contrario.
  - Los atípicos no se eliminan (son clientes reales de alto valor); se transforman con Yeo-Johnson (`PowerTransformer`).
  - Selección de 10 de las 17 variables como propuesta de partida, **evaluada experimentalmente** frente a 17, 16, 9 variables y PCA.
- **Modelamiento y evaluación:**
  - Número de grupos con codo, silueta, Davies-Bouldin, Calinski-Harabasz, estadístico gap, comparación con datos sin estructura y estabilidad por k.
  - Comparación de K-Means, clustering jerárquico (Ward) y mezcla gaussiana (GMM), con el acuerdo entre ellos medido por ARI.
  - Validación de estabilidad: otras semillas, submuestras del 80 %, *bootstrap*, y reproducción de **cada grupo** (Jaccard) frente a cambios de imputación, variables, transformación y algoritmo.
- **Perfilamiento de negocio:** estadísticas en unidades originales, validación con variables no usadas, nombres de segmentos asignados por reglas de comportamiento y estrategias comerciales diferenciadas.

## Estructura del repositorio

```
segmentacion-clientes-no-supervisado/
├── data/
│   ├── raw/                  # Conjunto de datos original sin modificar (cc_general.csv)
│   ├── processed/            # Datos limpios, escalados y con el grupo asignado (cc_limpio, cc_escalado, cc_segmentado)
│   └── README.md             # Diccionario de datos y hallazgos de calidad
├── notebooks/
│   ├── 01_exploracion.ipynb                  # Análisis exploratorio, distribuciones y correlaciones
│   ├── 02_limpieza.ipynb                     # Limpieza, tratamiento de nulos/atípicos y escalado
│   ├── 03_modelamiento_segmentacion.ipynb    # Selección de k, comparación de algoritmos y modelo final
│   └── 04_perfilamiento_segmentos.ipynb      # Perfil de cada segmento y estrategias comerciales
├── src/
│   ├── __init__.py
│   ├── preprocessing.py      # Clase PreprocesadorClientes (fit/transform con parámetros guardados)
│   ├── clustering.py         # Entrenamiento y predicción de modelos de agrupamiento
│   └── evaluation.py         # Métricas internas, estabilidad, gap y pruebas de robustez
├── models/                   # Objetos serializados (preprocesador.joblib, kmeans_segmentacion.joblib)
├── reports/
│   ├── figures/              # Gráficos exportados desde los notebooks
│   └── perfil_segmentos.csv  # Tabla resumen de cada segmento
├── deployment/
│   └── app.py                # Prototipo o aplicación de visualización de segmentos
├── presentation/             # Diapositivas y material de apoyo para la sustentación
├── requirements.txt          # Dependencias del proyecto en Python
└── README.md                 # Documentación principal del repositorio
```

## Fuente de datos

- **Archivo en repositorio:** `data/raw/cc_general.csv`
- **Enlace original:** [Credit Card Dataset for Clustering en Kaggle](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata/data)
- **Alcance:** registros de uso de tarjetas de crédito de 8,950 clientes activos (saldos, frecuencia de compras, avances en efectivo, límite de crédito y pagos). La ficha de Kaggle habla de un período de 6 meses, pero los datos indican que las frecuencias se calculan sobre `TENURE` (6 a 12 meses); ver `data/README.md`.
- **Diccionario de datos:** disponible en [`data/README.md`](data/README.md).

Los datos pertenecen a su fuente original; los términos de uso están en la página de Kaggle. En este repositorio se utilizan con fines exclusivamente académicos.

## Hallazgos iniciales del análisis exploratorio

El detalle completo está en `notebooks/01_exploracion.ipynb`.

- **Calidad:** no hay filas duplicadas y solo 2 variables tienen nulos. De los 313 nulos de `MINIMUM_PAYMENTS`, 240 pertenecen a clientes sin pagos (nulos estructurales).
- **Distribuciones:** 13 de las 17 variables tienen asimetría positiva mayor a 1, con colas largas en montos y conteos.
- **Atípicos:** corresponden a clientes de alto volumen coherentes entre sí; no son errores de captura.
- **Colinealidad:** `PURCHASES`–`ONEOFF_PURCHASES` (0.92), `PURCHASES_FREQUENCY`–`PURCHASES_INSTALLMENTS_FREQUENCY` (0.86) y `CASH_ADVANCE_FREQUENCY`–`CASH_ADVANCE_TRX` (0.80).
- **Comportamiento:** el 66 % de los clientes nunca paga el saldo completo y el 51.7 % no usa avances en efectivo.

![Matriz de correlación](reports/figures/06_correlaciones.png)

![Uso de la tarjeta](reports/figures/07_uso_tarjeta.png)

## Resultados del modelamiento

El detalle y las decisiones están en `notebooks/03_modelamiento_segmentacion.ipynb` y `notebooks/04_perfilamiento_segmentos.ipynb`.

- **Número de grupos: k = 4.** Ninguna métrica lo señala como óptimo: la silueta es más alta con k = 2 (0.289 frente a 0.262), Davies-Bouldin con k = 5 y Calinski-Harabasz solo baja al aumentar k. El estadístico gap crece sin estabilizarse, así que no hay un k "natural". Se eligió k = 4 por **criterio de negocio** entre candidatos igualmente estables: es el menor número de grupos que separa comportamientos con estrategias comerciales distintas, con grupos de 22 % a 31 %.
- **Hay estructura, pero débil.** La silueta (0.262) supera ampliamente la de datos con las variables mezcladas (máxima 0.096), pero está en el rango de estructura débil.
- **Algoritmo: K-Means.** Mejor que Ward y GMM en las tres métricas internas (silueta 0.262, Davies-Bouldin 1.42, Calinski-Harabasz 3,035); además tiene `predict`. Esas métricas favorecen por construcción a K-Means, y el acuerdo con los otros algoritmos es parcial (ARI de 0.57 a 0.68).
- **Estabilidad:** muy alta frente a la semilla y al remuestreo (ARI de 0.91 o más). Frente a cambios de variables o transformación es **moderada**: el segmento de avances en efectivo es el más sólido; la división fina entre los demás es menos estable. Las decisiones de imputación y el recorte de `CASH_ADVANCE_FREQUENCY` no cambian los grupos de forma relevante.
- **Segmentos** (numerados por tamaño; nombres asignados por reglas en el notebook 04):

| Segmento | Nombre | Clientes | Rasgo principal (mediana) |
|---|---|---|---|
| 0 | Dependientes de avances en efectivo | 31 % | Sin compras; avances de unos 1,270; nunca paga el total |
| 1 | Uso bajo | 25 % | Compras ocasionales y pequeñas; menor límite (2,300) |
| 2 | Compradores que pagan completo | 23 % | Compra casi todos los meses; saldo de unos 80; paga el total en más de la mitad de los ciclos |
| 3 | Uso intensivo con saldo | 22 % | Mayor límite (6,000), saldo, compras y pagos; también usa avances |

- **Limitaciones:** el conjunto no incluye rentabilidad ni mora, por lo que las estrategias comerciales son hipótesis a validar. Los segmentos 1 y 3 son los más difusos.

![Grupos en el plano PCA](reports/figures/15_segmentos_pca.png)

![Robustez de cada grupo](reports/figures/16_robustez_por_grupo.png)

## Cómo ejecutar el proyecto

1. Clonar el repositorio y entrar a la carpeta:

   ```bash
   git clone <URL-del-repositorio>
   cd segmentacion-clientes-no-supervisado
   ```

2. Crear un entorno virtual e instalar las dependencias:

   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   venv\Scripts\Activate.ps1       # Windows (PowerShell)
   pip install -r requirements.txt
   ```

3. Abrir los notebooks en orden (`01`, `02`, `03`, `04`) desde VS Code, o con Jupyter:

   ```bash
   python -m notebook
   ```

Los notebooks usan rutas relativas desde la carpeta `notebooks/`, por lo que deben ejecutarse desde ahí. Cada notebook usa los archivos que deja el anterior, así que hay que ejecutarlos en orden.

## Integrantes

- Jefferson Felipe Pinilla Bernal
- Natanael Barrera Carreño

Ingeniería de Sistemas · Analítica de Datos
