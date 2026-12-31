# ResearchPilot

ResearchPilot is a local research assistant that answers questions from a curated collection of academic papers.

You ask a question in the chat. ResearchPilot:

1. Searches the paper collection.
2. Retrieves the five most relevant passages.
3. Sends those passages to a local Ollama language model.
4. Creates an answer using only that evidence.
5. Shows numbered citations and links to the original papers.

If the papers do not contain enough evidence, ResearchPilot says **Insufficient evidence** instead of inventing an answer.

## Web search

Web search is an optional fallback, not the main answer source.

In the sidebar, turn on **Fallback web search**. If the paper collection has insufficient evidence, ResearchPilot searches the web for up to five results and displays:

- Result title
- Link
- Short description

Web results are outside the curated paper collection and are not verified by ResearchPilot. Review the linked sources yourself.

Web search runs only when:

- The local paper collection has insufficient evidence, and
- **Fallback web search** is enabled.

If web search is disabled, the app only shows the insufficient-evidence message. If the web search returns nothing, the app shows a connection/search information message.

Web search uses DuckDuckGo through the `ddgs` Python package.

## Main features

- Chat-style research questions
- Evidence-grounded answers
- Numbered citations
- Expandable cited passages
- Links to arXiv or PubMed Central
- Optional web-search fallback
- BM25 and dense retrieval code for evaluation

## Project folders

```text
app.py                 Streamlit chat interface
requirements.txt       Python dependencies
data/                  Papers, chunks, metadata, and evaluation questions
src/                   Collection, retrieval, generation, and evaluation code
tests/                 Unit tests
docs/                  Known limitations
results/               Evaluation outputs
```

The app currently uses the dense retriever. BM25 is mainly used for comparison in evaluation scripts.

## Requirements

- Python 3.12 recommended
- Ollama installed and running
- Internet access for dependency/model downloads and web search
- Enough memory for the embedding model and local language model

The current configuration uses:

- Embedding model: `BAAI/bge-small-en-v1.5`
- Ollama model: `qwen3.5:4b`
- Top passages: 5

## Setup

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install Ollama, then download the configured model:

```powershell
ollama pull qwen3.5:4b
```

Start Ollama if it is not already running:

```powershell
ollama serve
```

On Windows, the Ollama desktop app may already be running.

## Run the app

```powershell
streamlit run app.py
```

Open the local address shown by Streamlit.

The app requires:

- `data/chunks.jsonl`
- `data/metadata.csv`
- Ollama running with `qwen3.5:4b`

The first dense-retriever start may take longer because it creates embeddings for all chunks. A cached `data/emb_*.npy` file makes later starts faster.

## Using the app

1. Type a question.
2. Wait for retrieval and answer generation.
3. Read the answer and numbered citations.
4. Expand a citation to read the supporting passage.
5. Open the source paper when needed.
6. Enable **Fallback web search** if you want web links when local evidence is insufficient.
7. Select **New research chat** to clear the conversation.

Each question is answered independently.

## Tests and evaluation

```powershell
python -m pytest
python -m src.check_questions
python -m src.evaluate --split dev --corpus full
python -m src.evaluate --split test --corpus full
```

The evaluator reports Recall@5 and MRR@5. Results are summarized in `results/retrieval.md`.

## Known limitations

- PDF tables can lose row/column structure.
- Figures and charts are not interpreted.
- References can become separated from supporting text.
- Some chunks contain noisy or unrelated content.
- Web fallback links are not verified.
- Ollama must be running for answer generation.

More details are in `docs/limites.md`.

## License

No repository-level license file is currently included. Individual papers may have different licenses. Review the original paper record before redistributing or reusing paper content.
