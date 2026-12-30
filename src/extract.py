import re
import pymupdf
from .config import *

def clean(text):
    text = re.sub(r"-\n(?=[a-z])", "", text)
    text = re.split(r"\n\s*References\s*\n", text)[0]  # retire aussi les annexes
    return re.sub(r"\s+", " ", text).strip()

def main():
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    for path in sorted(PDF_DIR.glob("*.pdf")):
        with pymupdf.open(path) as doc:
            raw = "\n".join(page.get_text() for page in doc)
        (TEXT_DIR / f"{path.stem}.txt").write_text(clean(raw), encoding="utf-8")

if __name__ == "__main__":
    main()