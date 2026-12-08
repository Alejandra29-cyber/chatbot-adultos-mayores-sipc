import streamlit as st
from chatbot_logic import limpiar_texto_natural, procesar_interaccion, registrar_inicio_conversacion, precalentar_recursos

st.set_page_config(
    page_title="Asistente Personal de Apoyo",
    page_icon="💙",
    layout="centered"
)

st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Reduce el espacio vacío superior en la pantalla */
    .block-container,
    [data-testid="stAppViewBlockContainer"] {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
    }

    /* Fondo claro y amigable con alto contraste para adultos mayores y daltonismo */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stHeader"] {
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }

    .main-title { color: #1D4ED8 !important; font-weight: bold; font-size: 2.05rem !important; margin-top: 0 !important; margin-bottom: 0.25rem !important; }
    .subtitle-text { color: #1E293B !important; font-size: 1.18rem !important; line-height: 1.55 !important; margin-bottom: 0.65rem !important; }
    .chat-text { color: #0F172A !important; font-size: 1.22rem !important; line-height: 1.65 !important; }

    /* Tarjeta de orientación breve inspirada en consulta geriátrica clara */
    .care-card {
        background-color: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-left: 5px solid #1D4ED8;
        border-radius: 14px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.9rem;
    }

    .care-card-title {
        color: #1D4ED8 !important;
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.35rem 0 !important;
    }

    .care-card ul {
        margin: 0;
        padding-left: 1.25rem;
        color: #1E293B;
        font-size: 1.08rem;
        line-height: 1.5;
    }

    .care-card li {
        margin-bottom: 0.2rem;
    }

    /* Burbujas de chat limpias sobre fondo claro */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #CBD5E1 !important;
        border-radius: 14px !important;
        padding: 0.75rem 1rem !important;
        margin-bottom: 0.55rem !important;
    }

    h3 {
        color: #0F172A !important;
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        margin-bottom: 0.45rem !important;
    }

    /* Pestañas separadas: ambos textos visibles al instante y tamaño equilibrado */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.5rem !important;
        opacity: 1 !important;
    }

    [data-testid="stTabs"] button[data-baseweb="tab"] {
        min-height: 3.3rem !important;
        padding: 0.65rem 1.15rem !important;
        border-radius: 12px 12px 0 0 !important;
        background-color: #E2E8F0 !important;
        border: 1.5px solid #94A3B8 !important;
        border-bottom: none !important;
        opacity: 1 !important;
    }

    [data-testid="stTabs"] button[data-baseweb="tab"],
    [data-testid="stTabs"] button[data-baseweb="tab"] *,
    [data-testid="stTabs"] button[data-baseweb="tab"] p,
    [data-testid="stTabs"] button[data-baseweb="tab"] span,
    [data-testid="stTabs"] button[data-baseweb="tab"] div {
        font-size: 1.22rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
        opacity: 1 !important;
        margin: 0 !important;
        white-space: nowrap !important;
    }

    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
        border-bottom: 3px solid #F59E0B !important;
    }

    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"],
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] *,
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] p,
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] span,
    [data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] div {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    /* Botones amplios y accesibles */
    .stButton > button {
        min-height: 3.3rem !important;
        padding: 0.65rem 1.25rem !important;
        font-size: 1.18rem !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        border: 2px solid #0F4C81 !important;
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    .stButton > button:hover {
        background-color: #1E3A8A !important;
        border-color: #F59E0B !important;
    }

    /* Entrada de voz */
    [data-testid="stAudioInput"] label,
    [data-testid="stAudioInput"] label p {
        color: #0F172A !important;
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        opacity: 1 !important;
    }

    [data-testid="stAudioInput"] section {
        background-color: #FFFFFF !important;
        border-radius: 12px !important;
        border: 2px solid #2563EB !important;
    }

    /* Entrada de texto */
    [data-testid="stChatInput"] > div {
        background-color: #FFFFFF !important;
        border: 2px solid #2563EB !important;
        border-radius: 12px !important;
    }

    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #0F172A !important;
        font-size: 1.2rem !important;
        opacity: 1 !important;
    }

    [data-testid="stChatInput"] button {
        background-color: #1D4ED8 !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
        border: 2px solid #0F4C81 !important;
    }

    [data-testid="stChatInput"] button:hover {
        background-color: #1E3A8A !important;
        border-color: #F59E0B !important;
    }

    /* Ajuste automático en pantallas de teléfono */
    @media (max-width: 600px) {
        .main-title { font-size: 1.7rem !important; }
        .subtitle-text { font-size: 1.05rem !important; }
        .chat-text { font-size: 1.1rem !important; }
        .care-card { padding: 0.7rem 0.9rem; }
        .care-card-title { font-size: 1.05rem !important; }
        .care-card ul { font-size: 1rem; }
        h3 { font-size: 1.2rem !important; }
        [data-testid="stTabs"] button[data-baseweb="tab"] {
            min-height: 3rem !important;
            padding: 0.55rem 0.8rem !important;
        }
        [data-testid="stTabs"] button[data-baseweb="tab"],
        [data-testid="stTabs"] button[data-baseweb="tab"] *,
        [data-testid="stTabs"] button[data-baseweb="tab"] p,
        [data-testid="stTabs"] button[data-baseweb="tab"] span,
        [data-testid="stTabs"] button[data-baseweb="tab"] div {
            font-size: 1.05rem !important;
        }
        [data-testid="stAudioInput"] label,
        [data-testid="stAudioInput"] label p,
        [data-testid="stChatInput"] textarea,
        [data-testid="stChatInput"] textarea::placeholder {
            font-size: 1.05rem !important;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Carga (una sola vez, en caché) el cliente de Gemini, el dataset y el modelo, para que el primer mensaje no espere
precalentar_recursos()

st.markdown("<h1 class='main-title'>💙 Mi Asistente de Compañía</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Acompañamiento cercano por voz o texto para personas mayores y quienes las cuidan.</p>", unsafe_allow_html=True)

st.markdown("""
    <div class="care-card">
        <p class="care-card-title">Cómo te acompaña este espacio</p>
        <ul>
            <li><strong>Conversación tranquila:</strong> Habla o escribe a tu ritmo sobre tu día o cómo te sientes.</li>
            <li><strong>Apoyo oportuno:</strong> Si detecta un malestar importante, avisa al área de enfermería.</li>
            <li><strong>Lectura en voz alta:</strong> Escucha las respuestas y detén la voz cuando quieras.</li>
        </ul>
    </div>
""", unsafe_allow_html=True)


st.components.v1.html("""
    <div style="margin-bottom: 10px;">
        <button onclick="parent.window.speechSynthesis.cancel(); window.speechSynthesis.cancel();" style="background: #1D4ED8; color: #FFFFFF; border: 2px solid #F59E0B; padding: 10px 18px; border-radius: 12px; cursor: pointer; font-weight: 700; font-size: 16px;">
            Silenciar voz (Detener lectura) 🔇
        </button>
    </div>
""", height=56)

if "historial_chat" not in st.session_state:
    st.session_state.historial_chat = [
        {"role": "assistant", "content": "Hola. ¿En qué puedo ayudarte hoy?"}
    ]

# Inicio de conversación: se registra una sola vez por sesión en historial_interacciones.json
if "conversacion_registrada" not in st.session_state:
    registrar_inicio_conversacion(st.session_state.historial_chat[0]["content"])
    st.session_state.conversacion_registrada = True


if "ultimo_audio_procesado" not in st.session_state:
    st.session_state.ultimo_audio_procesado = None

if "audio_key" not in st.session_state:
    st.session_state.audio_key = 0

def reproducir_voz(texto):
    texto_seguro = limpiar_texto_natural(texto).replace('"', "'").replace('\n', ' ')
    script_js = f"""
    <script>
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance("{texto_seguro}");
        utterance.lang = "es-MX";
        utterance.rate = 0.95; 
        window.speechSynthesis.speak(utterance);
    </script>
    """
    st.components.v1.html(script_js, height=0)


for msg in st.session_state.historial_chat:
    with st.chat_message(msg["role"]):
        texto_mostrable = limpiar_texto_natural(msg["content"])
        st.markdown(f'<p class="chat-text">{texto_mostrable}</p>', unsafe_allow_html=True)
        if msg.get("audio"):
            st.audio(msg["audio"], format="audio/wav")


if st.session_state.historial_chat[-1]["role"] == "assistant":
    reproducir_voz(st.session_state.historial_chat[-1]["content"])


tab_voz, tab_texto = st.tabs(["🎙️ Apartado de Voz", "⌨️ Apartado de Texto"])

with tab_voz:
    st.markdown("### 🎙️ Dictado por Voz")
    audio_grabado = st.audio_input(
        "Presiona el botón para grabar tu mensaje de voz y habla con calma:",
        key=f"audio_widget_{st.session_state.audio_key}"
    )

    if audio_grabado:
        audio_bytes = audio_grabado.getvalue()
        
        if audio_bytes != st.session_state.ultimo_audio_procesado:
            st.session_state.ultimo_audio_procesado = audio_bytes
            
            st.session_state.historial_chat.append({
                "role": "user",
                "content": "[Mensaje de voz enviado]",
                "audio": audio_bytes
            })

            # Una sola llamada a Gemini transcribe y responde; la transcripción real pasa por la Regresión Logística,
            # se evalúa el riesgo, se decide el protocolo, se alerta a enfermería si hace falta y se guarda el turno.
            with st.spinner("Escuchando y procesando audio..."):
                respuesta_bot = procesar_interaccion("audio", st.session_state.historial_chat, audio_bytes=audio_bytes)

            st.session_state.historial_chat.append({"role": "assistant", "content": respuesta_bot})
            st.session_state.audio_key += 1
            st.rerun()

with tab_texto:
    st.markdown("### ⌨️ Escribir Mensaje")
    if entrada_usuario := st.chat_input("Escribe tu mensaje aquí si prefieres comunicarte por texto..."):
        st.session_state.historial_chat.append({"role": "user", "content": entrada_usuario})
        with st.chat_message("user"):
            st.markdown(f'<p class="chat-text">{entrada_usuario}</p>', unsafe_allow_html=True)

        with st.spinner("Procesando respuesta..."):
            respuesta_bot = procesar_interaccion("texto", st.session_state.historial_chat, texto=entrada_usuario)

        st.session_state.historial_chat.append({"role": "assistant", "content": respuesta_bot})
        st.rerun()