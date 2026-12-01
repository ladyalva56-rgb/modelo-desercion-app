import streamlit as st
import joblib
import numpy as np

# Configuración básica de la página
st.set_page_config(page_title="MARS · Modelo Predictivo", page_icon="🚀", layout="centered")

st.title("🎓 Predicción de Riesgo de Deserción · MARS")
st.write("Complete los datos del estudiante (notas en escala vigesimal de **0 a 20**):")

# 1. CARGAR EL MODELO ENTRENADO
# ⚠️ Verifica que este nombre coincida con el archivo .pkl de tu repositorio en GitHub
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo.pkl")

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el archivo del modelo: {e}")
    st.stop()

# 2. FORMULARIO DE ENTRADA (ESCALA 0 - 20)
matricula_dia = st.selectbox("¿Tiene la matrícula al día? (1 = Sí, 0 = No)", options=["No", "Sí"])
es_deudor = st.selectbox("¿Es deudor? (1 = Sí, 0 = No)", options=["No", "Sí"])
tiene_beca = st.selectbox("¿Tiene beca? (1 = Sí, 0 = No)", options=["No", "Sí"])

# Campos adaptados a escala 0 - 20
calificacion_20 = st.number_input("Calificación previa (0 - 20)", min_value=0.0, max_value=20.0, value=14.0, step=0.5)
nota_admision_20 = st.number_input("Nota de admisión (0 - 20)", min_value=0.0, max_value=20.0, value=13.0, step=0.5)

edad = st.number_input("Edad al matricularse", min_value=15, max_value=70, value=20, step=1)
codigo_carrera = st.number_input("Código de carrera", min_value=1, max_value=99999, value=9238, step=1)

# 3. BOTÓN DE CÁLCULO Y PREDICCIÓN
if st.button("Calcular"):
    # Convertir respuestas Sí/No a 1 y 0
    val_matricula = 1 if matricula_dia == "Sí" else 0
    val_deudor = 1 if es_deudor == "Sí" else 0
    val_beca = 1 if tiene_beca == "Sí" else 0

    # Convertir notas de escala 0-20 a la escala original del modelo (95.0 - 190.0)
    calificacion_modelo = 95.0 + (calificacion_20 / 20.0) * 95.0
    admision_modelo = 95.0 + (nota_admision_20 / 20.0) * 95.0

    # Orden de las 7 variables igual al formulario
    datos_entrada = np.array([[
        val_matricula,
        val_deudor,
        val_beca,
        calificacion_modelo,
        admision_modelo,
        edad,
        codigo_carrera
    ]])

    # Realizar predicción
    prediccion = modelo.predict(datos_entrada)[0]

    # Mostrar resultado
    st.markdown("---")
    if prediccion == 1:
        st.error("⚠️ **Riesgo Alto de Deserción:** Se recomienda derivar al estudiante a tutoría preventiva inmediata.")
    else:
        st.success("✅ **Riesgo Bajo de Deserción:** El estudiante presenta indicadores estables de permanencia.")

