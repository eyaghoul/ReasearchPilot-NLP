import json
import ollama
from .config import *

CHATS = DATA / "chats.json"

def load_chats():
    if CHATS.exists():
        return json.loads(CHATS.read_text(encoding="utf-8"))
    return []

def write(chats):
    CHATS.write_text(json.dumps(chats, ensure_ascii=False), encoding="utf-8")

def save_chat(chat_id, messages):
    chats = [c for c in load_chats() if c["id"] != chat_id]
    title = messages[0]["text"][:40]
    write([{"id": chat_id, "title": title, "messages": messages}] + chats)

def clear_chats():
    write([])

def standalone(question, messages):
    """Réécrit une question de suivi pour qu'elle soit compréhensible seule."""
    if not messages:
        return question
    past = "\n".join(f"{m['role']}: {m['text'][:500]}" for m in messages[-6:])
    r = ollama.chat(model=LLM_MODEL, think=False, options={"temperature": 0, "seed": SEED},
        messages=[{"role": "user", "content":
            f"Conversation:\n{past}\n\nNew question: {question}\n\n"
            "Rewrite the new question so it can be understood without the conversation. "
            "If it already can, repeat it unchanged. Reply with the question only."}])
    return r["message"]["content"].strip() or question