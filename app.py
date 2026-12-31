
import streamlit as st

from src.bm25 import load
from src.dense import DenseRetriever
from src.generate import answer


@st.cache_resource
def retriever():
    return DenseRetriever(load())


st.title("ResearchPilot")
st.write("An Intelligent Assistant for Scientific Literature Discovery and Question Answering")

question = st.text_input("Question (in English)")

if question:
    with st.spinner("Searching scientific papers..."):
        hits = retriever().search(question)
        text, _, invalid = answer(question, hits)

    st.subheader("Answer")
    st.write(text)

    if invalid:
        st.warning(f"Invalid citations: {invalid}")

    st.subheader("Retrieved Sources")

    for i, h in enumerate(hits, 1):
        with st.expander(f"[{i}] {h['title']}"):
            st.write(h["text"])
            st.write(
                f"https://aclanthology.org/{h['paper_id']}/"
            )
