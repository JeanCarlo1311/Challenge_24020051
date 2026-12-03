# ==============================================================================
# app.py - Sistema Híbrido de Mantenimiento Predictivo (ML + Groq)
# ==============================================================================
import streamlit as st
import pandas as pd
import joblib
from groq import Groq

st.set_page_config(page_title="Mantenimiento Predictivo", page_icon="🏭", layout="wide")

# --- Modelo ML (solo depende del .pkl, no del CSV) ---
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

modelo = cargar_modelo()

st.title("🏭 Sistema Predictivo de Mantenimiento Industrial")
st.write("**Machine Learning (Scikit-Learn)** para diagnosticar + **Groq API** para generar la Orden de Trabajo.")

# --- Controles laterales ---
st.sidebar.header("🔧 Lecturas de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, step=0.1)
horas = st.sidebar.slider("Horas de operación", 0, 6000, 300, step=10)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 170.0, 92.0, step=0.5)

# --- Tarjetas de métricas ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

NOMBRES = {0: "OPERACIÓN NORMAL", 1: "MANTENIMIENTO PREVENTIVO", 2: "FALLO CRÍTICO"}

if st.button("🔍 Evaluar Maquinaria", type="primary"):
    datos = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion,
    }])

    estado = int(modelo.predict(datos)[0])
    probas = modelo.predict_proba(datos)[0]
    # Probabilidad de la clase predicha (busca su posición en classes_)
    prob = probas[list(modelo.classes_).index(estado)] * 100

    st.subheader("📊 Diagnóstico del Modelo Predictivo")
    if estado == 0:
        st.success(f"✅ **{NOMBRES[0]}** (Probabilidad: {prob:.1f}%)")
    elif estado == 1:
        st.warning(f"⚠️ **{NOMBRES[1]}** (Probabilidad: {prob:.1f}%)")
    else:
        st.error(f"🚨 **{NOMBRES[2]}** (Probabilidad: {prob:.1f}%)")

    with st.expander("Ver probabilidades por clase"):
        for c, p in zip(modelo.classes_, probas):
            st.write(f"{NOMBRES[int(c)]}: {p * 100:.1f}%")

    # --- Orden de Trabajo con Groq ---
    st.subheader("🤖 Orden de Trabajo (Groq API)")

    lecturas = (
        f"- Temperatura: {temperatura} °C\n"
        f"- Vibración: {vibracion} mm/s\n"
        f"- Horas de operación: {horas} hrs\n"
        f"- Presión: {presion} PSI\n"
        f"- Diagnóstico del modelo ML: {NOMBRES[estado]} ({prob:.1f}%)"
    )

    if estado == 0:
        prompt_usuario = (
            f"Lecturas de una máquina:\n{lecturas}\n\n"
            "Emite un dictamen breve (máximo 4 líneas) de monitoreo preventivo de rutina."
        )
    else:
        urgencia = "PREVENTIVA" if estado == 1 else "URGENTE (paro inmediato)"
        prompt_usuario = (
            f"Lecturas de una máquina:\n{lecturas}\n\n"
            f"Genera una ORDEN DE TRABAJO {urgencia} en Markdown con estas secciones:\n"
            "1. **Folio** (formato OT-AAAA-XXXX)\n"
            "2. **Diagnóstico**\n"
            "3. **Acciones Técnicas** (exactamente 3, concretas)\n"
            "4. **Equipo de Seguridad (EPP)** requerido"
        )

    # Si la API falla, el diagnóstico de ML ya se mostró arriba y la app no colapsa
    try:
        try:
            api_key = st.secrets["GROQ_API_KEY"]
        except Exception:
            api_key = None

        if not api_key:
            raise ValueError("No se encontró GROQ_API_KEY en st.secrets.")

        client = Groq(api_key=api_key)

        with st.spinner("Generando con Groq..."):
            modelos_activos = [
                m.id for m in client.models.list().data
                if not any(x in m.id.lower() for x in ["whisper", "guard", "tts", "playai", "embed"])
            ]
            if not modelos_activos:
                raise RuntimeError("No hay modelos de chat disponibles en la cuenta de Groq.")

            modelo_groq = next((m for m in modelos_activos if "llama" in m.lower()), modelos_activos[0])

            completion = client.chat.completions.create(
                model=modelo_groq,
                messages=[
                    {"role": "system", "content": "Eres un Jefe de Mantenimiento Industrial experto en seguridad y confiabilidad de maquinaria."},
                    {"role": "user", "content": prompt_usuario},
                ],
                temperature=0.5,
                max_tokens=1024,
            )

        st.caption(f"⚡ Modelo Groq utilizado: `{modelo_groq}`")
        st.markdown(completion.choices[0].message.content)

    except Exception as e:
        st.warning("⚠️ No se pudo generar la Orden de Trabajo con Groq. El diagnóstico de ML sigue siendo válido.")
        st.caption(f"Detalle técnico: {e}")