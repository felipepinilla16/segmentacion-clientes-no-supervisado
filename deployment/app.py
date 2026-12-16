"""Prototipo: asigna un cliente de tarjeta de crédito a su segmento.

Usa los objetos que dejan los notebooks:
- models/preprocesador.joblib      (notebook 02): limpia y transforma con los parámetros del entrenamiento.
- models/kmeans_segmentacion.joblib (notebook 03): modelo K-Means final.
- reports/perfil_segmentos.csv     (notebook 04): nombre, perfil y estrategia de cada segmento.

Ejecutar desde la carpeta del proyecto:

    streamlit run deployment/app.py

Los segmentos describen tendencias de comportamiento (estructura de grupos débil: silueta 0.26),
y las estrategias son hipótesis a validar. No es una decisión automática de crédito.
"""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))  # permite que joblib encuentre la clase de src/preprocessing.py
from src import preprocessing as pp  # noqa: E402

VARIABLES = pp.VARIABLES_MODELADO
DESCRIPCION = {
    "BALANCE": "Saldo actual",
    "PURCHASES": "Total comprado",
    "INSTALLMENTS_PURCHASES": "Total comprado a cuotas",
    "CASH_ADVANCE": "Total retirado como avance en efectivo",
    "PURCHASES_FREQUENCY": "Frecuencia de compras (0 a 1)",
    "CASH_ADVANCE_FREQUENCY": "Frecuencia de avances en efectivo",
    "CREDIT_LIMIT": "Límite de crédito",
    "PAYMENTS": "Total pagado",
    "MINIMUM_PAYMENTS": "Pago mínimo exigido",
    "PRC_FULL_PAYMENT": "Proporción de ciclos con pago total (0 a 1)",
}
PROPORCIONES = {"PURCHASES_FREQUENCY", "CASH_ADVANCE_FREQUENCY", "PRC_FULL_PAYMENT"}

st.set_page_config(page_title="Segmentación de clientes", layout="wide")


@st.cache_resource
def cargar_modelos():
    preprocesador = joblib.load(RAIZ / "models" / "preprocesador.joblib")
    modelo = joblib.load(RAIZ / "models" / "kmeans_segmentacion.joblib")
    return preprocesador, modelo


@st.cache_data
def cargar_perfiles():
    perfil = pd.read_csv(RAIZ / "reports" / "perfil_segmentos.csv", index_col="segmento", encoding="utf-8-sig")
    base = pd.read_csv(RAIZ / "data" / "raw" / "cc_general.csv")
    return perfil, base[VARIABLES].median()


def segmentar(df_clientes, preprocesador, modelo):
    """Devuelve el segmento y el margen de cada cliente (qué tan claro es frente al segundo más cercano)."""
    X = preprocesador.transform(df_clientes)
    distancias = np.sort(modelo.transform(X), axis=1)
    margen = 1 - distancias[:, 0] / distancias[:, 1]   # 0 = en la frontera entre dos segmentos
    return modelo.predict(X), margen


try:
    preprocesador, modelo = cargar_modelos()
    perfil, medianas_base = cargar_perfiles()
except FileNotFoundError as error:
    st.error(f"Falta un archivo: {error.filename}. Ejecuta los notebooks 01 a 04 en orden para generarlo.")
    st.stop()

st.title("Segmentación de clientes de tarjeta de crédito")
st.caption("Prototipo académico. Los segmentos describen comportamiento de uso; las estrategias son hipótesis a validar.")

tab_uno, tab_varios, tab_segmentos = st.tabs(["Un cliente", "Varios clientes (CSV)", "Los segmentos"])

# ---------------------------------------------------------------- un cliente
with tab_uno:
    st.write("Ingresa los datos del cliente. Los valores iniciales son la mediana de la base.")
    valores = {}
    columnas = st.columns(2)
    for i, variable in enumerate(VARIABLES):
        with columnas[i % 2]:
            if variable == "MINIMUM_PAYMENTS":
                desconocido = st.checkbox("No conozco el pago mínimo (se estima a partir del saldo)", value=False)
            if variable in PROPORCIONES:
                valores[variable] = st.number_input(f"{variable} · {DESCRIPCION[variable]}", 0.0, 2.0,
                                                    float(round(medianas_base[variable], 2)), 0.01, key=variable)
            else:
                valores[variable] = st.number_input(f"{variable} · {DESCRIPCION[variable]}", 0.0,
                                                    value=float(round(medianas_base[variable], 2)), step=10.0, key=variable)
    if desconocido:
        valores["MINIMUM_PAYMENTS"] = np.nan

    if st.button("Segmentar cliente", type="primary"):
        segmento, margen = segmentar(pd.DataFrame([valores]), preprocesador, modelo)
        g, m = int(segmento[0]), float(margen[0])
        fila = perfil.loc[g]

        st.subheader(f"Segmento {g}: {fila['nombre']}")
        if m < 0.10:
            st.warning(f"Este cliente está cerca de la frontera con otro segmento (margen {m:.2f}). "
                       "La asignación es menos clara; es habitual con una estructura de grupos débil.")
        else:
            st.success(f"Asignación clara (margen {m:.2f}).")

        datos_cliente = preprocesador.limpiar(pd.DataFrame([valores]))[VARIABLES].iloc[0]   # con el pago mínimo estimado si faltaba
        comparacion = pd.DataFrame({"Cliente": datos_cliente.astype(float), "Mediana del segmento": fila[VARIABLES].astype(float)})
        if desconocido:
            comparacion = comparacion.rename(index={"MINIMUM_PAYMENTS": "MINIMUM_PAYMENTS (estimado)"})
        st.dataframe(comparacion.round(2))
        st.markdown(f"**Estrategia sugerida (hipótesis):** {fila['estrategia']}")

# ---------------------------------------------------------------- varios clientes
with tab_varios:
    st.write("Sube un CSV con estas columnas (puede traer otras, se ignoran). `MINIMUM_PAYMENTS` puede ir vacío.")
    st.code(", ".join(VARIABLES))
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        datos = pd.read_csv(archivo)
        faltantes = [c for c in VARIABLES if c not in datos.columns]
        if faltantes:
            st.error(f"Faltan columnas: {', '.join(faltantes)}")
        elif datos[[c for c in VARIABLES if c != "MINIMUM_PAYMENTS"]].isna().any().any():
            st.error("Hay valores vacíos en columnas distintas de MINIMUM_PAYMENTS. Complétalos antes de segmentar.")
        else:
            segmentos, margenes = segmentar(datos, preprocesador, modelo)
            resultado = datos.assign(SEGMENTO=segmentos, SEGMENTO_NOMBRE=perfil.loc[segmentos, "nombre"].values,
                                     MARGEN=margenes.round(3))
            st.dataframe(resultado.head(50))
            st.bar_chart(resultado["SEGMENTO_NOMBRE"].value_counts())
            st.download_button("Descargar resultado (CSV)", resultado.to_csv(index=False).encode("utf-8"),
                               "clientes_segmentados.csv", "text/csv")

# ---------------------------------------------------------------- segmentos
with tab_segmentos:
    resumen = perfil[["nombre", "clientes", "% de clientes"] + VARIABLES]
    st.dataframe(resumen.round(2))
    for g, fila in perfil.iterrows():
        with st.expander(f"Segmento {g}: {fila['nombre']}"):
            st.write(fila["estrategia"])
    figura = RAIZ / "reports" / "figures" / "15_segmentos_pca.png"
    if figura.exists():
        st.image(str(figura), caption="Los segmentos se solapan en los bordes: estructura de grupos débil pero real.")
