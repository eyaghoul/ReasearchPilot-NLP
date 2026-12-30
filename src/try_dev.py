from .bm25 import load
from .dense import DenseRetriever
from .generate import answer
from .config import *

retriever = DenseRetriever(load())
for q in load(QUESTIONS):
    if q["split"] == "dev":
        text, cited, invalid = answer(q["question"], retriever.search(q["question"]))
        print(q["id"], "answerable:", q["answerable"], "-", q["question"])
        print(text, "| invalid citations:", invalid, "\n")