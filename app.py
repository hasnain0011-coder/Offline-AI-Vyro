import streamlit as st
from llama_cpp import Llama
import os

# ---------- Page setup ----------
st.set_page_config(page_title="Offline AI Chat", layout="centered")
st.title("🧠 Offline AI Chat (Vyro)")

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "models", "llm", "mistral-7b-instruct-q4.gguf")
)

# ---------- Load model once ----------
@st.cache_resource
def load_model():
    return Llama(
        model_path=MODEL_PATH,
        n_ctx=1024,
        n_threads=4,
        verbose=False
    )

llm = load_model()

# ---------- Session memory ----------
if "history" not in st.session_state:
    st.session_state.history = []

def build_prompt(history, user_input):
    prompt = "You are a helpful offline AI assistant.\n\n"
    for h in history:
        prompt += f"User: {h['user']}\nAssistant: {h['assistant']}\n"
    prompt += f"User: {user_input}\nAssistant:"
    return prompt

# ---------- Display chat ----------
for msg in st.session_state.history:
    st.chat_message("user").write(msg["user"])
    st.chat_message("assistant").write(msg["assistant"])

# ---------- Input ----------
user_input = st.chat_input("Type your message...")

if user_input:
    st.chat_message("user").write(user_input)

    prompt = build_prompt(st.session_state.history, user_input)

    result = llm(
        prompt,
        max_tokens=256,
        temperature=0.7,
        repeat_penalty=1.1,
        stop=["User:"]
    )

    reply = result["choices"][0]["text"].strip()

    st.chat_message("assistant").write(reply)

    st.session_state.history.append({
        "user": user_input,
        "assistant": reply
    })
