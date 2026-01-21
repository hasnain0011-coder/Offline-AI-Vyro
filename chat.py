from llama_cpp import Llama
import os

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(
    os.path.join(BASE_DIR, "..", "..", "models", "llm", "mistral-7b-instruct-q4.gguf")
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# ---------- Load model ----------
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=1024,       # Safe for 8 GB RAM
    n_threads=4,      # Adjust if needed
    verbose=False
)

# ---------- Memory ----------
history = []

def build_prompt(history, user_input):
    prompt = "You are a helpful offline AI assistant.\n\n"
    for h in history:
        prompt += f"User: {h['user']}\nAssistant: {h['assistant']}\n"
    prompt += f"User: {user_input}\nAssistant:"
    return prompt

# ---------- Chat loop ----------
print("\nOffline AI Chat (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    prompt = build_prompt(history, user_input)

    result = llm(
        prompt,
        max_tokens=256,
        temperature=0.7,
        repeat_penalty=1.1,
        stop=["User:"]
    )

    reply = result["choices"][0]["text"].strip()

    print("\nAssistant:", reply, "\n")

    history.append({
        "user": user_input,
        "assistant": reply
    })
