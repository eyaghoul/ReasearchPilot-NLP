from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PDF_DIR, TEXT_DIR = DATA / "pdf", DATA / "text"
META = DATA / "metadata.csv"
CHUNKS = DATA / "chunks.jsonl"
ABSTRACTS = DATA / "abstracts.jsonl"
QUESTIONS = DATA / "eval" / "questions.jsonl"
RESULTS = ROOT / "results"

VOLUMES = ["2023.acl-long", "2024.acl-long", "2024.naacl-long", "2024.emnlp-main"]
KEYWORDS = ["retrieval-augmented", "retrieval augmented", "hallucination",
            "faithfulness", "question answering"]
MAX_PAPERS = 150
CHUNK_WORDS, OVERLAP = 200, 40
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "qwen3.5:4b"
TOP_K, SEED = 5, 42