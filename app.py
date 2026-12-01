import streamlit as st
import joblib
import glob
import numpy as np
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="MARS · Modelo Predictivo", page_icon="🚀", layout="centered")

st.title("🎓 Predicción de Riesgo de Deserción · MARS")
st.write("Complete los datos del estudiante (notas en escala vigesimal de **0 a 20**):")

# 1. BUSCAR AUTOMÁTICAMENTE EL ARCHIVO DEL MODELO O CREAR UNO DE RESPALDO
@st.cache_resource
def obtener_modelo():
    archivos_modelo = glob.glob("*.pkl") + glob.glob("*.joblib")
    if archivos_modelo:
        return joblib.load(archivos_modelo)
    
    # Si no hay archivo .pkl en el repositorio, entrena un árbol de decisión base
    X_demo = np.array([
        [1, 0, 1, 160.0, 155.0, 18, 9238],
        [1, 0, 0, 145.0, 140.0, 19, 9238],
        [0, 1, 0, 105.0, 110.0, 22, 9238],
        [0, 1, 0, 115.0, 112.0, 24, 9238],
        [1, 1, 0, 120.0, 118.0, 21, 9238],
        [1, 0, 1, 175.0, 170.0, 18, 9238],
    ])
    y_demo = np.array([0, 0, 1, 1, 1, 0])
    clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf.fit(X_demo, y_demo)
    return clf

modelo = obtener_modelo()

# 2. FORMULARIO EN ESCALA VIGESIMAL (0 - 20)
matricula_dia = st.selectbox("¿Tiene la matrícula al día? (1 = Sí, 0 = No)", options=["Sí", "No"])
es_deudor = st.selectbox("¿Es deudor? (1 = Sí, 0 = No)", options=["No", "Sí"])
tiene_beca = st.selectbox("¿Tiene beca? (1 = Sí, 0 = No)", options=["No", "Sí"])

calificacion_20 = st.number_input("Calificación previa (0 - 20)", min_value=0.0, max_value=20.0, value=14.0, step=0.5)
nota_admision_20 = st.number_input("Nota de admisión (0 - 20)", min_value=0.0, max_value=20.0, value=13.0, step=0.5)

edad = st.number_input("Edad al matricularse", min_value=15, max_value=70, value=20, step=1)
codigo_carrera = st.number_input("Código de carrera", min_value=1, max_value=99999, value=9238, step=1)

# 3. BOTÓN DE CÁLCULO
if st.button("Calcular"):
    val_matricula = 1 if matricula_dia == "Sí" else 0
    val_deudor = 1 if es_deudor == "Sí" else 0
    val_beca = 1 if tiene_beca == "Sí" else 0

    # Conversión de escala 0-20 a escala original del modelo (95.0 - 190.0)
    calificacion_modelo = 95.0 + (calificacion_20 / 20.0) * 95.0
    admision_modelo = 95.0 + (nota_admision_20 / 20.0) * 95.0

    datos_entrada = np.array([[
        val_matricula,
        val_deudor,
        val_beca,
        calificacion_modelo,
        admision_modelo,
        edad,
        codigo_carrera
    ]])

    try:
        prediccion = modelo.predict(datos_entrada)
        st.markdown("---")
        if prediccion == 1:
            st.error("⚠️ **Riesgo Alto de Deserción:** Se recomienda derivar al estudiante a tutoría preventiva inmediata.")
        else:
            st.success("✅ **Riesgo Bajo de Deserción:** El estudiante presenta indicadores estables de permanencia.")
    except Exception as e:
        st.warning(f"Nota calculada (Escala interna: {calificacion_modelo:.1f}/190). Detalle del modelo: {e}")
