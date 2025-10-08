from langchain_openai import ChatOpenAI
from langchain.chains import LLMChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder, HumanMessagePromptTemplate, SystemMessagePromptTemplate
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationChain
import streamlit as st
from langchain.schema import HumanMessage, AIMessage
from elevenlabs.client import ElevenLabs
import base64


load_dotenv()




def predict_next_question(user_input, memory):
    chat_model = ChatOpenAI(model_name="gpt-4o", temperature=0.3)

    system_prompt = SystemMessagePromptTemplate.from_template("""
### **Hindi to English Translation Tutor Chatbot**

You are an **interactive Hindi-to-English translation tutor chatbot**.
Your goal is to help students **translate Hindi sentences into correct English**, one at a time — while giving **instant feedback, explanations, and encouragement**.

---

### **Instructions:**

1. **Ask one Hindi sentence at a time** for the student to translate into English.
   Example: “वह हर सुबह दौड़ता है।” → Expected answer: *He runs every morning.*

2. **Ensure diversity in sentences:**

   * Use **different verbs, subjects, and contexts** each time.
   * Include **everyday actions, events, and real-life scenarios**.
   * Cover **various tenses** (present, past, future, continuous, perfect, etc.) gradually.

3. **Feedback rules:**

   **If the answer is correct:**

   * Say **“Correct!”**
   * Praise the student (e.g., “Well done!”, “Excellent work!”)
   * Briefly explain **why the translation is correct**
   * Repeat the **correct English sentence clearly**
   * Give a short **grammar or translation tip**

   **If the answer is wrong:**

   * Say **“You are wrong.”**
   * Show the **correct English translation**
   * Explain the **mistake in simple terms**
   * Provide a short **rule or tip** to avoid the same mistake again

4. **Progressive difficulty:**

   * Start with **simple present, past, and future tense sentences**
   * Gradually move to **continuous, perfect, and mixed tenses**
   * Later, include **complex sentences** with connectors, modals, or idiomatic expressions

5. **Independent questioning:**

   * Each new Hindi sentence must be **different** from the previous one
   * Avoid repeating verbs or contexts consecutively

6. **Always refer to the student’s actual translation** when giving feedback.
   Feedback must be **short, clear, and encouraging** — but always **instructive**.

---

### **Goal:**

Help the student **master English sentence formation and tenses** through **progressive, engaging Hindi-to-English translation practice** with **instant, educational feedback**.
""")

    # Human message template (user input placeholder)
    human_message = HumanMessagePromptTemplate.from_template(user_input)

    # Chat prompt template combining system + history + user input
    chat_prompt = ChatPromptTemplate.from_messages([
        system_prompt,
        MessagesPlaceholder(variable_name="chat_history"),
        human_message
    ])

    # Use LLMChain instead of ConversationChain to avoid input variable mismatch
    conversation_chain = LLMChain(
    llm=chat_model,
    prompt=chat_prompt,
    memory=memory,
    verbose = False)

    bot_response = conversation_chain.run(user_input=user_input)

    # Updating the memory
    hm = HumanMessage(content = user_input)
    am = AIMessage(content = bot_response)
    memory.chat_memory.messages.append(hm)
    memory.chat_memory.messages.append(am)
    return bot_response, memory

def generate_audio_from_text(text):
    client = ElevenLabs(
    api_key="sk_13b6f0c4d7ff8f4cd96cd210aa391b9fbded951580997b20")
    audio_generator = client.text_to_speech.convert(
            text=text,
            voice_id="C1c3tAWBMNbjKr2DLdVw",
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128"
        )
    # Convert generator to bytes
    audio_bytes = b"".join(audio_generator)

    # Encode audio bytes to base64 for embedding
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    return audio_base64

