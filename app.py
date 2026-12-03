import joblib
import pandas as pd
import streamlit as st
from groq import Groq

st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="⚙️",
    layout="wide",
)

MAPA_ESTADOS = {
    0: "Operación Normal",
    1: "Mantenimiento Preventivo",
    2: "Fallo Crítico",
}

EXCLUIDOS = (
    "whisper",
    "guard",
    "tts",
    "playai",
    "orpheus",
    "embed",
    "moderation",
    "safety",
)


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


def obtener_modelos_chat(client: Groq) -> list[str]:
    modelos = client.models.list().data
    candidatos = [
        m.id
        for m in modelos
        if not any(palabra in m.id.lower() for palabra in EXCLUIDOS)
    ]
    preferidos = [m for m in candidatos if "llama" in m.lower() or "qwen" in m.lower() or "gemma" in m.lower()]
    ordenados = preferidos + [m for m in candidatos if m not in preferidos]
    if not ordenados:
        raise RuntimeError("No se encontraron modelos de chat disponibles en Groq.")
    return ordenados


def generar_dictamen_o_orden(
    estado: int,
    probs: list[float],
    lecturas: dict[str, float],
) -> tuple[str | None, str | None]:
    try:
        api_key = st.secrets["GROQ_API_KEY"]
        if not api_key or "tu_clave" in api_key:
            raise ValueError("GROQ_API_KEY no configurada.")

        client = Groq(api_key=api_key)
        modelos_disponibles = obtener_modelos_chat(client)

        if estado == 0:
            instruccion_estado = (
                "El estado es 0 (Operación Normal). Emite ÚNICAMENTE un dictamen "
                "breve de monitoreo preventivo (2 a 4 líneas máximo) confirmando "
                "que los parámetros están estables y recomendando seguimiento "
                "rutinario. NO generes Orden de Trabajo, NO pongas Folio ni EPP."
            )
        else:
            instruccion_estado = (
                f"El estado es {estado} ({MAPA_ESTADOS.get(estado)}). Genera una "
                "Orden de Trabajo en Markdown que incluya obligatoriamente estos "
                "4 apartados:\n"
                "- **Folio**\n"
                "- **Diagnóstico**\n"
                "- **3 Acciones Técnicas** (numeradas, concretas y por prioridad)\n"
                "- **Equipo de Seguridad (EPP)**"
            )

        system_prompt = (
            "Eres el Jefe de Mantenimiento Industrial de una planta de "
            "manufactura automatizada. Responde siempre en español técnico, "
            "claro y directo. Sigue estrictamente la instrucción del estado."
        )

        user_prompt = (
            f"{instruccion_estado}\n\n"
            f"Estado predicho: {estado} ({MAPA_ESTADOS.get(estado, 'Desconocido')})\n"
            f"Probabilidades [0 Normal, 1 Preventivo, 2 Crítico]: "
            f"{probs[0]*100:.1f}%, {probs[1]*100:.1f}%, {probs[2]*100:.1f}%\n"
            f"Lecturas actuales: temperatura={lecturas['temperatura_c']} °C, "
            f"vibración={lecturas['vibracion_mms']} mm/s, "
            f"horas_operacion={lecturas['horas_operacion']} hrs, "
            f"presión={lecturas['presion_psi']} PSI."
        )

        ultimo_error = None
        for modelo_id in modelos_disponibles[:5]:
            try:
                respuesta = client.chat.completions.create(
                    model=modelo_id,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                )
                contenido = respuesta.choices[0].message.content
                if contenido:
                    return contenido, None
            except Exception as exc:
                ultimo_error = exc
                continue

        raise RuntimeError(f"Ningún modelo respondió correctamente. Último error: {ultimo_error}")

    except Exception as exc:
        aviso = (
            "No fue posible generar el reporte con Groq API "
            f"(se mantiene el diagnóstico de Machine Learning). Detalle: {exc}"
        )
        return None, aviso


modelo = cargar_modelo()

st.title("⚙️ Sistema Predictivo de Mantenimiento Industrial")
st.caption("Telemetría de maquinaria, clasificación multiclase y órdenes de trabajo")

st.sidebar.header("🎛️ Telemetría de Sensores")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, step=0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, step=0.1)
horas = st.sidebar.number_input("Horas de Operación", min_value=0, max_value=10000, value=300, step=50)
presion = st.sidebar.slider("Presión (PSI)", 50.0, 180.0, 92.0, step=0.5)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Temperatura", f"{temperatura} °C")
col2.metric("Vibración", f"{vibracion} mm/s")
col3.metric("Operación", f"{horas} hrs")
col4.metric("Presión", f"{presion} PSI")

entrada_df = pd.DataFrame(
    [
        {
            "temperatura_c": temperatura,
            "vibracion_mms": vibracion,
            "horas_operacion": horas,
            "presion_psi": presion,
        }
    ]
)

prediccion = int(modelo.predict(entrada_df)[0])
probabilidades = modelo.predict_proba(entrada_df)[0]

st.subheader("🩺 Diagnóstico del Modelo")
etiqueta_estado = MAPA_ESTADOS.get(prediccion, f"Estado {prediccion}")
prob_estado = probabilidades[prediccion] * 100

if prediccion == 0:
    st.success(f"**Estado {prediccion} — {etiqueta_estado}** | Probabilidad: **{prob_estado:.1f}%**")
elif prediccion == 1:
    st.warning(f"**Estado {prediccion} — {etiqueta_estado}** | Probabilidad: **{prob_estado:.1f}%**")
else:
    st.error(f"**Estado {prediccion} — {etiqueta_estado}** | Probabilidad: **{prob_estado:.1f}%**")

df_probs = pd.DataFrame(
    {
        "Estado": ["0 - Operación Normal", "1 - Mantenimiento Preventivo", "2 - Fallo Crítico"],
        "Probabilidad (%)": [round(float(p) * 100, 2) for p in probabilidades],
    }
)
st.dataframe(df_probs, use_container_width=True, hide_index=True)

st.subheader("📋 Dictamen / Orden de Trabajo")
lecturas_actuales = {
    "temperatura_c": temperatura,
    "vibracion_mms": vibracion,
    "horas_operacion": horas,
    "presion_psi": presion,
}

with st.spinner("Consultando respuesta..."):
    texto_ia, error_ia = generar_dictamen_o_orden(prediccion, probabilidades, lecturas_actuales)

if error_ia:
    st.warning(error_ia)
if texto_ia:
    st.markdown(texto_ia)