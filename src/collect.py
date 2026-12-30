import csv, random, time
import requests
from acl_anthology import Anthology
from .config import *

def select():
    anthology = Anthology.from_repo()  # nécessite git
    found = []
    for vid in VOLUMES:
        for p in anthology.get_volume(vid).papers():
            title = str(p.title)
            abstract = str(p.abstract) if p.abstract else ""
            text = (title + " " + abstract).lower()
            if abstract and any(k in text for k in KEYWORDS):
                found.append({
                    "paper_id": p.full_id, "title": title,
                    "authors": "; ".join(f"{a.name.first} {a.name.last}" for a in p.authors),
                    "abstract": abstract,
                    "url": f"https://aclanthology.org/{p.full_id}.pdf",
                    "licence": "CC BY 4.0"})
    random.seed(SEED)
    random.shuffle(found)
    return found[:MAX_PAPERS]

def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    if META.exists():  # reproduit exactement le même corpus
        with META.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = select()
        with META.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        path = PDF_DIR / f"{row['paper_id']}.pdf"
        if path.exists():
            continue
        r = requests.get(row["url"], timeout=60)
        if r.ok:
            path.write_bytes(r.content)
        else:
            print("échec", row["paper_id"], r.status_code)
        time.sleep(1)  # politesse envers le serveur

if __name__ == "__main__":
    main()