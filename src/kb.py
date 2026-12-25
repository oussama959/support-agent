"""The shop's knowledge base: every file of docs/ -> one Chroma collection "kb".

Markdown files are split by section (## title): each passage keeps its document
and section name, e.g. "[shipping.md > Shipping costs]". A passage = one topic,
so the search finds it more easily (phase 3 lesson: contextual headers).
Other formats (PDF, DOCX, TXT) use the generic chunking of index.py.

To update the documents: edit or replace the files in docs/, then run
    uv run src/kb.py
"""
import re
import sys
import time
from pathlib import Path

from index import (PROVIDER, _embed_batch, add_pages, collection, delete_session,
                   reserve_daily, search)
from ingest import READERS, ingest

KB = "kb"
DOCS = Path(__file__).resolve().parent.parent / "docs"
MAX_SECTION = 1500          # a very long section is cut in 2 or more passages


def markdown_passages(path):
    text = path.read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", text, re.M)
    title = title.group(1).strip() if title else path.stem
    parts = re.split(r"^## ", text, flags=re.M)
    # Text before the first "## " (e.g. the price table of products.md) is a section too,
    # unless it only holds the title and the "> fictional shop" note.
    intro = "\n".join(l for l in parts[0].splitlines() if not l.startswith("# ") and "fictional online shop" not in l).strip()
    sections = ([("Overview", intro)] if intro else []) + \
               [(part.partition("\n")[0], part.partition("\n")[2]) for part in parts[1:]]
    passages = []
    for n, (section, body) in enumerate(sections):
        body = body.strip()
        for k in range(0, len(body), MAX_SECTION):
            passages.append({
                "id": f"{path.name}#{n}#{k // MAX_SECTION}",
                "text": f"[{path.name} > {section.strip()}]\n{title}\n{body[k:k + MAX_SECTION]}",
                "meta": {"source": path.name, "section": section.strip()},
            })
    return passages


def rebuild():
    """Delete the knowledge base and index docs/ again (a few seconds, ~1 Gemini call per 20 passages)."""
    start = time.time()
    delete_session(KB)
    total = 0
    for path in sorted(DOCS.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in READERS:
            continue
        if suffix == ".md":
            passages = markdown_passages(path)
            if PROVIDER == "gemini":
                reserve_daily(len(passages), "upload")
            collection(KB).upsert(ids=[p["id"] for p in passages],
                                  documents=[p["text"] for p in passages],
                                  embeddings=_embed_batch([p["text"] for p in passages]),
                                  metadatas=[p["meta"] for p in passages])
            n = len(passages)
        else:
            pages, _ = ingest(path)
            n = add_pages(KB, pages)
        print(f"   {path.name:<16} {n} passages")
        total += n
    print(f"Base de connaissances : {total} passages en {time.time() - start:.1f} s")
    return total


if __name__ == "__main__":
    rebuild()
    for q in sys.argv[1:] or ["How much is standard delivery to France?",
                              "Puis-je retourner une bougie que j'ai déjà allumée ?",
                              "Combien coûte votre vase en céramique bleu ?"]:
        print(f"\nQ: {q}")
        for rank, h in enumerate(search(KB, q), start=1):
            print(f"  #{rank} {h['score']:.3f} | {h['text'].splitlines()[0]}")