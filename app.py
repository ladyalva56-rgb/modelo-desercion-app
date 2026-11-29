import joblib
import pandas as pd
import streamlit as st

TITULO = "MARS · Alerta Temprana de Deserción"
DESCRIPCION = "Ingrese los datos iniciales del estudiante para calcular el riesgo de abandono."
RESULTADO = "Probabilidad de abandono académico"
SI_SUPERA = "Asignar tutoría preventiva y seguimiento"
NO_SUPERA = "Riesgo bajo · Seguimiento regular"

ETIQUETAS = {
    "Tuition fees up to date": "¿Tiene la matrícula al día? (1 = Sí, 0 = No)",
    "Debtor": "¿Es deudor? (1 = Sí, 0 = No)",
    "Scholarship holder": "¿Tiene beca? (1 = Sí, 0 = No)",
    "Previous qualification (grade)": "Calificación previa de ingreso",
    "Admission grade": "Nota de admisión",
    "Age at enrollment": "Edad al matricularse",
    "Course": "Código de carrera"
}

OPCIONES = {
    "Tuition fees up to date": {1: "Sí", 0: "No"},
    "Debtor": {1: "Sí", 0: "No"},
    "Scholarship holder": {1: "Sí", 0: "No"}
}

GRUPOS = {}
AVISO = "MARS · Modelo de apoyo preventivo con datos públicos. La decisión final de tutoría la toma un coordinador académico."

st.set_page_config(page_title=TITULO)

@st.cache_resource
def cargar_paquete():
    return joblib.load("modelo.joblib")

paquete = cargar_paquete()
modelo = paquete["modelo"]
TIPO = paquete.get("tipo", "clasificacion")
COLUMNAS = paquete["columnas"]
PISTAS = paquete.get("pistas", COLUMNAS)
CAMPOS = paquete.get("campos", {})

st.title(TITULO)
st.write(DESCRIPCION)

with st.form("caso"):
    valores = {}
    for pista in PISTAS:
        campo = CAMPOS.get(pista, {"tipo": "numero"})
        texto = ETIQUETAS.get(pista, pista.replace("_", " ").capitalize())

        if campo["tipo"] == "opciones":
            valores[pista] = st.selectbox(texto, campo["opciones"],
                                          format_func=lambda v, p=pista: str(OPCIONES.get(p, {}).get(v, v)))
        elif campo.get("entero", True):
            valores[pista] = st.number_input(texto, min_value=int(campo.get("min", 0)),
                                             max_value=int(campo.get("max", 10**9)),
                                             value=int(campo.get("valor", campo.get("min", 0))), step=1)
        else:
            valores[pista] = st.number_input(texto, min_value=float(campo["min"]),
                                             max_value=float(campo["max"]), value=float(campo["valor"]))

    enviar = st.form_submit_button("Calcular")

if enviar:
    caso = pd.get_dummies(pd.DataFrame([valores]), dtype=int)
    caso = caso.reindex(columns=COLUMNAS, fill_value=0)

    if TIPO == "clasificacion":
        UMBRAL = paquete["umbral"]
        p = float(modelo.predict_proba(caso)[0, 1])
        st.metric(RESULTADO, f"{p:.0%}")
        if p > UMBRAL:
            st.warning(f"{SI_SUPERA} (supera el umbral de {UMBRAL:.0%}).")
        else:
            st.success(f"{NO_SUPERA} (no supera el umbral de {UMBRAL:.0%}).")
    elif TIPO == "regresion":
        valor = float(modelo.predict(caso)[0])
        st.metric(RESULTADO, f"{valor:,.2f}")
    else:
        grupo = int(modelo.predict(caso)[0])
        st.metric(RESULTADO, GRUPOS.get(grupo, f"Grupo {grupo}"))

    st.caption(AVISO)
