import streamlit as st
import csv
from pathlib import Path

from src.bm25 import load
from src.dense import DenseRetriever
from src.generate import answer
from src.web import web_search
from src.agent import run_agent
st.set_page_config(page_title="ResearchPilot", page_icon="RP", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    :root {
        --rp-bg: #f6f7fb; --rp-ink: #172033; --rp-muted: #697386;
        --rp-line: #e7eaf0; --rp-indigo-dark: #4545b8;
    }
    .stApp {
        background: radial-gradient(circle at 82% 8%, rgba(91,91,214,.055), transparent 24rem), var(--rp-bg);
        color: #1f2937;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li,
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"] { color: #263246; }
    .stMarkdown p { line-height: 1.65; }
    [data-testid="stSidebar"] { background: rgba(255,255,255,.92); border-right: 1px solid var(--rp-line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.25rem; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stMainBlockContainer"] { max-width: 980px; padding-top: 2.5rem; padding-bottom: 7rem; }
    .brand-mark {
        width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
        background: linear-gradient(145deg, #6d6de1, #4949b8); color: white;
        font-size: .78rem; font-weight: 800; box-shadow: 0 8px 18px rgba(91,91,214,.20);
    }
    .rp-hero { text-align: center; max-width: 720px; margin: 1.5rem auto 2.2rem; padding: 1.5rem 1rem .5rem; }
    .rp-kicker {
        display: inline-flex; align-items: center; gap: .45rem; border: 1px solid #e2e4f3;
        background: rgba(255,255,255,.78); border-radius: 999px; padding: .38rem .7rem;
        color: #6667b4; font-size: .76rem; font-weight: 700; text-transform: uppercase;
    }
    .rp-kicker-dot { width: 6px; height: 6px; border-radius: 50%; background: #6b6bdc; }
    .rp-hero h1 {
        margin: .85rem 0 .55rem; color: var(--rp-ink); font-size: clamp(2.15rem, 4vw, 3.45rem);
        line-height: 1.08; letter-spacing: -.045em; font-weight: 780;
    }
    .rp-hero p { margin: 0 auto; max-width: 610px; color: var(--rp-muted); font-size: 1.02rem; line-height: 1.65; }
    [class*="st-key-prompt_"] button {
        min-height: 78px; border: 1px solid var(--rp-line); border-radius: 14px;
        background: rgba(255,255,255,.92); color: #394155; text-align: left;
        padding: .75rem .9rem; white-space: normal; line-height: 1.35;
    }
    [class*="st-key-prompt_"] button:hover {
        border-color: #cfcff2; box-shadow: 0 8px 20px rgba(91,91,214,.08); color: var(--rp-indigo-dark);
    }
    [data-testid="stChatInput"] {
        max-width: 980px; margin: auto; border: 1px solid #dde1ea; border-radius: 18px;
        background: rgba(255,255,255,.98); box-shadow: 0 12px 35px rgba(24,32,51,.10);
    }
    [data-testid="stChatInput"] textarea { font-size: .96rem; }
    [data-testid="stChatMessage"] {
        max-width: 860px; margin: 0 auto; border: 1px solid #dfe4ec;
        border-radius: 14px; padding: 1rem 1.1rem; background: #ffffff; color: #263246;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        color: #263246; font-size: 1rem; line-height: 1.65;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {
        color: #172033;
    }
    [data-testid="stChatMessage"] [data-testid="chatAvatarIcon"] {
        background: #eceefd; color: #4545b8; font-weight: 800;
    }
    [data-testid="stExpander"] { border: 1px solid var(--rp-line) !important; border-radius: 12px !important; background: white; }
    [data-testid="stExpander"] summary { color: #4c5264; font-weight: 650; }
    .rp-source-label {
        margin: 1.2rem 0 .55rem; color: var(--rp-muted); font-size: .78rem;
        font-weight: 750; letter-spacing: .08em; text-transform: uppercase;
    }
    .rp-sidebar-brand { display: flex; align-items: center; gap: .7rem; margin-bottom: .25rem; }
    .rp-sidebar-brand strong { color: var(--rp-ink); font-size: 1.05rem; }
    .rp-sidebar-copy { color: var(--rp-muted); line-height: 1.55; margin: .7rem 0 1.2rem; }
    .rp-stats { display: grid; grid-template-columns: 1fr 1fr; gap: .55rem; margin: 1rem 0 1.25rem; }
    .rp-stat { border: 1px solid var(--rp-line); border-radius: 12px; background: #fafbfe; padding: .65rem; }
    .rp-stat strong { display: block; color: var(--rp-ink); font-size: 1.05rem; }
    .rp-stat span { color: var(--rp-muted); font-size: .72rem; }
    [data-testid="stSidebar"] .stButton > button {
        border-radius: 10px; border: 1px solid var(--rp-line); background: white; color: #454c60;
    }
    [data-testid="stSidebar"] .stButton > button:hover { border-color: #cfcff2; color: var(--rp-indigo-dark); }
    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] { padding-top: 1.25rem; }
        .rp-hero { margin-top: .5rem; }
        .rp-hero h1 { font-size: 2.15rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the papers (slow the first time)…")
def get_retriever():
    return DenseRetriever(load())


def ask(question, use_web):
    hits = get_retriever().search(question)
    text, cited, invalid = answer(question, hits)
    message = {"role": "assistant", "text": text, "sources": [], "web": None, "invalid": invalid}
    if "INSUFFICIENT_EVIDENCE" in text:
        message["text"] = "**Insufficient evidence** in the paper collection."
        message["invalid"] = []
        if use_web:
            message["web"] = web_search(question)
    else:
        message["sources"] = [(i, hits[i - 1]) for i in cited if 1 <= i <= len(hits)]
    return message


def paper_url(paper_id):
    if str(paper_id).startswith("PMC"):
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{paper_id}/"
    return f"https://arxiv.org/abs/{paper_id}"


def show(message):
    st.markdown(message["text"])
    if message.get("invalid"):
        st.warning(f"Invalid citation numbers: {message['invalid']}")
    if message.get("sources"):
        st.markdown('<div class="rp-source-label">Cited passages</div>', unsafe_allow_html=True)
    for number, hit in message.get("sources", []):
        with st.expander(f"[{number}] {hit['title']}"):
            st.write(hit["text"])
            st.markdown(f"[Open the paper]({paper_url(hit['paper_id'])})")
    if message.get("web") is not None:
        if not message["web"]:
            st.info("The web search returned nothing. Check your connection and try again.")
            return
        st.markdown("#### Found on the web")
        st.caption("These links are outside the paper collection and have not been verified.")
        for result in message["web"]:
            with st.container(border=True):
                title = result.get("title", "Result").replace("[", "(").replace("]", ")")
                st.markdown(f"**[{title}]({result.get('href', '')})**")
                st.caption(result.get("body", "")[:250])


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown(
        """
        <div class="rp-sidebar-brand">
            <div class="brand-mark">RP</div>
            <strong>ResearchPilot</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="rp-sidebar-copy">Evidence-grounded answers from a curated research library.</p>',
        unsafe_allow_html=True,
    )

    metadata_path = Path("data") / "metadata.csv"
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
        metadata = list(csv.DictReader(metadata_file))
    themes = len({row["theme"] for row in metadata if row.get("theme")})

    st.markdown(
        f"""
        <div class="rp-stats">
            <div class="rp-stat"><strong>{len(metadata)}</strong><span>Papers</span></div>
            <div class="rp-stat"><strong>{themes}</strong><span>Research areas</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    use_web = st.toggle("Fallback web search", value=True)
    st.caption("Use the web only when the paper collection has no answer.")

    if st.button("New research chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption("Each question is answered independently.")

prompt = st.chat_input("Ask about a method, finding, or comparison...")

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if not st.session_state.messages and not prompt:
    st.markdown(
        """
        <section class="rp-hero">
            <div class="rp-kicker"><span class="rp-kicker-dot"></span> Research intelligence</div>
            <h1>Explore the evidence.</h1>
            <p>Ask a focused question and ResearchPilot will retrieve relevant passages,
            synthesize the findings, and link every answer back to the source.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    suggestions = [
        ("How does RAG reduce hallucinations?", "Compare retrieval with generation"),
        ("When should a Transformer replace an RNN?", "Explore architecture tradeoffs"),
        ("What improves few-shot learning?", "Review scaling and prompting"),
        ("How are deep learning methods used in medicine?", "Survey clinical applications"),
    ]
    cols = st.columns(2)
    for index, (question, detail) in enumerate(suggestions):
        with cols[index % 2]:
            if st.button(f"{question}\n\n{detail}", key=f"prompt_{index}", use_container_width=True):
                st.session_state.pending_prompt = question
                st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="You" if message["role"] == "user" else "RP"):
        show(message)

if prompt:
    user = {"role": "user", "text": prompt}
    st.session_state.messages.append(user)
    with st.chat_message("user", avatar="You"):
        show(user)
    with st.chat_message("assistant", avatar="RP"):
        try:
            with st.spinner("Retrieving passages and synthesizing evidence…"):
                reply = ask(prompt, use_web)
        except Exception as error:
            reply = {"role": "assistant",
                     "text": f"I couldn't answer. Check that Ollama is running.\n\n`{str(error)[:200]}`"}
        show(reply)
    st.session_state.messages.append(reply)