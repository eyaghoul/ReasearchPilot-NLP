import ollama

from .config import LLM_MODEL, SEED
from .generate import answer

DECIDE = ("A search of NLP research papers did not answer the question. "
          "If the topic belongs to NLP or machine learning, reply exactly "
          "'PAPERS: <a better search query>'. Otherwise reply exactly 'WEB'.")


def decide(question):
    reply = ollama.chat(model=LLM_MODEL, think=False,
                        messages=[{"role": "system", "content": DECIDE},
                                  {"role": "user", "content": question}],
                        options={"temperature": 0, "seed": SEED, "num_ctx": 2048})
    return reply["message"]["content"].strip()


def run_agent(question, retriever, max_retries=1):
    query, steps = question, []
    for attempt in range(max_retries + 1):
        hits = retriever.search(query)
        text, cited, invalid = answer(question, hits)
        steps.append(f"Searched the papers for: {query}")
        if "INSUFFICIENT_EVIDENCE" not in text or attempt == max_retries:
            break
        choice = decide(question)
        steps.append(f"Model decided: {choice[:150]}")
        if not choice.upper().startswith("PAPERS:"):
            break
        lines = choice.split(":", 1)[1].strip().splitlines()
        query = lines[0] if lines else question
    return hits, text, cited, invalid, steps