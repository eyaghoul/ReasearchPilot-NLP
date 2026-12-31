import csv
import html
import uuid
from pathlib import Path
import streamlit as st

from src.bm25 import load
from src.dense import DenseRetriever
from src.generate import answer
from src.history import load_chats, save_chat, clear_chats, standalone

st.set_page_config(page_title="ResearchPilot", page_icon="RP", layout="wide",
                   initial_sidebar_state="expanded")

# Palette: ink blue #14284b, paper #fdfcf8, rule #e4e0d4, highlighter #ffef6b
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600;8..60,700&display=swap');
    :root {
        --ink: #14284b; --text: #243047; --muted: #5d677a;
        --paper: #fdfcf8; --shelf: #f5f2e9; --rule: #e4e0d4; --marker: #ffef6b;
        --serif: 'Source Serif 4', 'Iowan Old Style', Georgia, serif;
    }
    .stApp { background: var(--paper); color: var(--text); color-scheme: light; }
    /* Keep the paper look without a theme file, even if the system is in dark mode */
    [data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] { background: var(--paper); }
    [data-testid="stChatInput"] div { background: #fff; }
    [data-testid="stChatInput"] textarea { color: var(--text); caret-color: var(--ink); }
    [data-testid="stChatInput"] textarea::placeholder { color: var(--muted); }
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"], [data-testid="stSpinner"] { color: var(--text); }
    [data-testid="stHeader"] button, [data-testid="stToolbar"] * { color: var(--ink); }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary svg { background: var(--shelf); color: var(--ink); }
    [data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 3rem; padding-bottom: 8rem; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        font-family: var(--serif); color: var(--ink); letter-spacing: -.01em;
    }

    /* Sidebar: the catalogue desk */
    [data-testid="stSidebar"] { background: var(--ink); }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label { color: #e8ecf5; }
    .rp-brand { font-family: var(--serif); font-size: 1.5rem; font-weight: 700; color: #fff; }
    .rp-copy { font-family: var(--serif); font-style: italic; line-height: 1.55; }
    .rp-stats { border-top: 1px solid #3a4d72; margin: .5rem 0 1rem; }
    .rp-stat { display: flex; justify-content: space-between; align-items: baseline;
               border-bottom: 1px solid #3a4d72; padding: .6rem 0; }
    [data-testid="stSidebar"] .rp-stat strong { font-family: var(--serif); font-size: 1.4rem; color: var(--marker); }
    [data-testid="stSidebar"] .stButton button {
        background: var(--paper); border: 1px solid var(--paper); border-radius: 4px;
    }
    [data-testid="stSidebar"] .stButton button p { color: var(--ink); font-weight: 700; }
    [data-testid="stSidebar"] .stButton button:hover { background: var(--marker); border-color: var(--marker); }

    [data-testid="stSidebar"] [data-testid="stCheckbox"] label > span + div { background: #566a92; }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected="true"] > span + div { background: var(--marker); }
    [data-testid="stSidebar"] [data-testid="stCheckbox"] label > span + div > div { background: var(--ink); }

    /* Title page */
    .rp-hero { border-top: 3px double var(--ink); border-bottom: 1px solid var(--rule);
               text-align: center; padding: 2.4rem 1rem 2rem; margin-bottom: 1.6rem; }
    .rp-kicker { font-size: .74rem; font-weight: 700; letter-spacing: .18em;
                 text-transform: uppercase; color: var(--muted); }
    .stApp .rp-hero h1 { font-size: clamp(2.3rem, 5vw, 3.5rem); line-height: 1.1; margin: .6rem 0; }
    .rp-hero p { font-family: var(--serif); font-size: 1.12rem; color: var(--muted);
                 max-width: 580px; margin: 0 auto; }

    /* Suggested questions */
    [class*="st-key-prompt_"] button {
        min-height: 104px; background: #fff; border: 1px solid var(--rule);
        border-left: 4px solid var(--ink); border-radius: 4px; justify-content: flex-start;
    }
    [class*="st-key-prompt_"] button div, [class*="st-key-prompt_"] button span {
        white-space: normal; overflow: visible; text-overflow: clip; text-align: left;
    }
    [class*="st-key-prompt_"] button p { display: block; white-space: normal; text-align: left; color: var(--text); }
    [class*="st-key-prompt_"] button p:first-child {
        font-family: var(--serif); font-size: 1.08rem; font-weight: 600; color: var(--ink);
    }
    [class*="st-key-prompt_"] button:hover { border-color: var(--ink); background: var(--shelf); }

    /* Conversation */
    [data-testid="stChatMessage"] { background: #fff; border: 1px solid var(--rule);
                                    border-radius: 6px; padding: 1.1rem 1.2rem; }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        font-family: var(--serif); font-size: 1.1rem; line-height: 1.7; color: var(--text);
    }
    [data-testid="stChatInput"] { border: 1px solid var(--ink); border-radius: 6px; background: #fff; }

    /* Cited passages */
    .rp-source-label { border-bottom: 1px solid var(--ink); color: var(--ink); margin: 1.2rem 0 .4rem;
                       font-size: .75rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; }
    [data-testid="stExpander"] details { border: 1px solid var(--rule); border-radius: 4px; background: var(--paper); }
    [data-testid="stExpander"] summary p { font-weight: 600; color: var(--ink); }
    .rp-passage { font-family: var(--serif); font-size: 1.04rem; line-height: 1.85; margin: 0 0 .6rem; }
    .rp-passage mark {
        background: linear-gradient(transparent 8%, var(--marker) 8%, var(--marker) 92%, transparent 92%);
        color: #1b2233; padding: 0 .18em;
        -webkit-box-decoration-break: clone; box-decoration-break: clone;
    }
    .rp-link { color: var(--ink) !important; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the papers (slow the first time)…")
def get_retriever():
    return DenseRetriever(load())


def context_prompt(question, previous):
    """Give the model the recent conversation while keeping the paper passages as evidence."""
    if not previous:
        return question
    exchanges = []
    for message in previous[-8:]:
        role = "User" if message["role"] == "user" else "ResearchPilot"
        text = " ".join(message.get("text", "").split())
        if text:
            exchanges.append(f"{role}: {text[:700]}")
    if not exchanges:
        return question
    return (
        "Previous conversation:\n"
        + "\n".join(exchanges)
        + "\n\nCurrent question:\n"
        + question
        + "\n\nUse the previous conversation only to interpret references in the current question "
        "(for example: 'it', 'that method', or 'compare it'). Answer the current question "
        "using the numbered passages only."
    )


def ask(question, use_web, previous):
    query = standalone(question, previous)
    hits = get_retriever().search(query)
    text, cited, invalid = answer(context_prompt(question, previous), hits)
    message = {"role": "assistant", "text": text, "sources": [], "web": None,
               "invalid": invalid, "query": query if query != question else None}
    if "INSUFFICIENT_EVIDENCE" in text:
        message["text"] = "**Insufficient evidence** in the paper collection."
        message["invalid"] = []
        if use_web:
            try:
                from src.web import web_search
                message["web"] = web_search(query)
            except ImportError:
                message["web"] = []
    else:
        message["sources"] = [(i, hits[i - 1]) for i in cited if 1 <= i <= len(hits)]
    return message


def paper_url(paper_id):
    if str(paper_id).startswith("PMC"):
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{paper_id}/"
    return f"https://arxiv.org/abs/{paper_id}"


def show(message):
    if message.get("query"):
        st.caption(f"Searched as: {message['query']}")
    st.markdown(message["text"])
    if message.get("invalid"):
        st.warning(f"Invalid citation numbers: {message['invalid']}")
    if message.get("sources"):
        st.markdown('<div class="rp-source-label">Cited passages</div>', unsafe_allow_html=True)
    for number, hit in message.get("sources", []):
        with st.expander(f"[{number}] {hit['title']}", expanded=True):
            # Escaped, so paper text is shown literally and never read as HTML or Markdown
            passage = html.escape(" ".join(hit["text"].split()))
            url = html.escape(paper_url(hit["paper_id"]))
            st.html(
                f'<p class="rp-passage"><mark>{passage}</mark></p>'
                f'<a class="rp-link" href="{url}" target="_blank">Open the paper</a>'
            )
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


def new_chat():
    st.session_state.messages = []
    st.session_state.chat_id = uuid.uuid4().hex


if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_id" not in st.session_state:
    st.session_state.chat_id = uuid.uuid4().hex
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

with st.sidebar:
    st.markdown('<div class="rp-brand">ResearchPilot</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="rp-copy">Evidence-grounded answers from a curated research library.</p>',
        unsafe_allow_html=True,
    )

    metadata_path = Path("data") / "metadata.csv"
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
        metadata = list(csv.DictReader(metadata_file))
    themes = len({row["theme"] for row in metadata if row.get("theme")})

    st.markdown(
        f"""
        <div class="rp-stats">
            <div class="rp-stat"><span>Papers</span><strong>{len(metadata)}</strong></div>
            <div class="rp-stat"><span>Research areas</span><strong>{themes}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    use_web = st.toggle("Fallback web search", value=True)
    st.markdown("Use the web only when the paper collection has no answer.")

    if st.button("New research chat", use_container_width=True):
        new_chat()
        st.rerun()

    st.markdown("**History**")
    for chat in load_chats()[:10]:
        if st.button(chat["title"], key=f"chat_{chat['id']}", use_container_width=True):
            st.session_state.chat_id = chat["id"]
            st.session_state.messages = chat["messages"]
            st.rerun()

    if st.button("Clear history", use_container_width=True):
        clear_chats()
        new_chat()
        st.rerun()

prompt = st.chat_input("Ask about a method, finding, or comparison...")

if st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if not st.session_state.messages and not prompt:
    st.markdown(
        """
        <section class="rp-hero">
            <div class="rp-kicker">The reading room</div>
            <h1>Explore the evidence.</h1>
            <p>Ask a focused question. ResearchPilot retrieves relevant passages,
            synthesizes the findings and shows you where they came from.</p>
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
    with st.chat_message(message["role"]):
        show(message)

if prompt:
    previous = list(st.session_state.messages)
    user = {"role": "user", "text": prompt}
    st.session_state.messages.append(user)
    with st.chat_message("user"):
        show(user)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving passages and synthesizing evidence…"):
                reply = ask(prompt, use_web, previous)
        except Exception as error:
            reply = {"role": "assistant",
                     "text": f"I couldn't answer. Check that Ollama is running.\n\n`{str(error)[:200]}`"}
        show(reply)
    st.session_state.messages.append(reply)
    save_chat(st.session_state.chat_id, st.session_state.messages)
    st.rerun()