import streamlit as st
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage
import speech_recognition as sr
import base64
import preprocessor as pre  # Make sure your module has these functions
from audio_recorder_streamlit import audio_recorder
import tempfile
from openai import OpenAI
import os
# import whisper  # or your preferred ASR model
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
# --- Page Config ---
st.set_page_config(page_title="🎤 Voice Chat UI", layout="centered")
st.title("🎤 Voice Chat UI")

# --- Initialize session state ---
if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

if 'history' not in st.session_state:
    st.session_state.history = []

if 'user_input' not in st.session_state:
    st.session_state.user_input = ""

# --- Conversation Display ---
st.subheader("Conversation History")
for entry in st.session_state.history:
    st.markdown(f"**{entry['sender']}:** {entry['message']}")

# --- Columns for buttons ---
col1, col2 = st.columns(2)

# --- Speaker button ---
with col1:
    if st.button("🔊 Speaker"):
        if st.session_state.user_input.strip() == "":
            st.warning("Please provide input first via mic.")
        else:
            with st.spinner("Generating response..."):
                # Get AI response
                response, st.session_state.memory = pre.predict_next_question(
                    user_input=st.session_state.user_input,
                    memory=st.session_state.memory
                )

                # Update memory
                st.session_state.memory.chat_memory.messages.append(HumanMessage(content=st.session_state.user_input))
                st.session_state.memory.chat_memory.messages.append(AIMessage(content=response))

                # Generate audio
                audio_base64 = pre.generate_audio_from_text(response)
                st.markdown(
                    f"""
                    <audio autoplay>
                        <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
                    </audio>
                    """,
                    unsafe_allow_html=True
                )

                # Update conversation history
                st.session_state.history.append({"sender": "AI", "message": response})


# --- Mic button ---
with col2:
    audio_bytes = audio_recorder(text="Mic", recording_color="#ff4b4b", neutral_color="#6aa36f")
    if audio_bytes:
        # Save to a temporary WAV file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        # Transcribe using OpenAI Whisper
        with open(tmp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                model="gpt-4o-mini-transcribe",  # fastest + accurate Whisper variant
                file=audio_file
            )
            user_text = transcription.text
            st.session_state.user_input = user_text
            st.session_state.history.append({"sender": "Human", "message": user_text})

# --- Optional: clear conversation ---
if st.button("🗑️ Clear Conversation"):
    st.session_state.history = []
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    st.session_state.user_input = ""
    st.success("Conversation cleared!")

