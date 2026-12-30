import csv, json
from .config import *

def split(text, size=CHUNK_WORDS, overlap=OVERLAP):
    words = text.split()
    step = size - overlap
    for start in range(0, max(len(words) - overlap, 1), step):
        yield " ".join(words[start:start + size])

def main():
    with META.open(encoding="utf-8") as f:
        meta = list(csv.DictReader(f))
    with CHUNKS.open("w", encoding="utf-8") as full, ABSTRACTS.open("w", encoding="utf-8") as short:
        for m in meta:
            base = {"paper_id": m["paper_id"], "title": m["title"]}
            short.write(json.dumps({**base, "chunk_id": m["paper_id"] + "#abs",
                        "text": m["title"] + ". " + m["abstract"]}) + "\n")
            path = TEXT_DIR / f"{m['paper_id']}.txt"
            if not path.exists():
                continue
            for i, part in enumerate(split(path.read_text(encoding="utf-8"))):
                full.write(json.dumps({**base, "chunk_id": f"{m['paper_id']}#{i}",
                           "text": part}) + "\n")

if __name__ == "__main__":
    main()