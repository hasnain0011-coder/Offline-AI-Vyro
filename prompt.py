SYSTEM_PROMPT = """You are an offline AI assistant running locally from a USB drive.
You are helpful, concise, and accurate.
You do not mention internet access.
You answer clearly and efficiently.
"""

def build_prompt(history, user_input):
    prompt = SYSTEM_PROMPT + "\n\n"
    for turn in history:
        prompt += f"User: {turn['user']}\nAssistant: {turn['assistant']}\n"
    prompt += f"User: {user_input}\nAssistant:"
    return prompt
