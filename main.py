import streamlit as st
from langchain.memory import ConversationBufferMemory
from langchain.schema import HumanMessage, AIMessage
import speech_recognition as sr
import base64
import preprocessor as pre  # Make sure your module has these functions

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

                # Ensure response is a string
                # if isinstance(response, list):
                #     response_text = response[0]
                # else:
                #     response_text = str(response)

                # Update memory
                st.session_state.memory.chat_memory.messages.append(HumanMessage(content=st.session_state.user_input))
                st.session_state.memory.chat_memory.messages.append(AIMessage(content=response))

                # Generate audio
                # audio_bytes = pre.generate_audio_from_text(response)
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
    if st.button("🎙️ Mic"):
        recognizer = sr.Recognizer()
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            st.info("Listening... Please speak into the microphone.")
            audio_data = recognizer.listen(source, timeout=5, phrase_time_limit=10)
            user_text = recognizer.recognize_google(audio_data)
            st.session_state.user_input = user_text
            st.session_state.history.append({"sender": "Human", "message": user_text})

# --- Optional: clear conversation ---
if st.button("🗑️ Clear Conversation"):
    st.session_state.history = []
    st.session_state.memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    st.session_state.user_input = ""
    st.success("Conversation cleared!")

