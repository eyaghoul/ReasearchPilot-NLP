from src.agent import run_agent
def ask(question, use_web):
    hits, text, cited, invalid, steps = run_agent(question, get_retriever())
    message = {"role": "assistant", "text": text, "sources": [], "web": None, "invalid": invalid}
    if "INSUFFICIENT_EVIDENCE" in text:
        message["text"] = "**Insufficient evidence** in the paper collection."
        message["invalid"] = []
        if use_web:
            message["web"] = web_search(question)
            steps.append("Searched the web")
    else:
        message["sources"] = [(i, hits[i - 1]) for i in cited if 1 <= i <= len(hits)]
    message["text"] += "\n\n" + "\n".join(f"- *{step}*" for step in steps)
    return message
