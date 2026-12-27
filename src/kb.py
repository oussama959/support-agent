"""The shop's knowledge base: every file of docs/ -> one Chroma collection "kb".

Markdown files are split by section (## title): each passage keeps its document
and section name, e.g. "[shipping.md > Shipping costs]". A passage = one topic,
so the search finds it more easily (phase 3 lesson: contextual headers).
Other formats (PDF, DOCX, TXT) use the generic chunking of index.py.

To update the documents: edit or replace the files in docs/, then run
    uv run src/kb.py
and commit kb_vectors.json with the documents (only changed passages call the Gemini API).
"""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from index import (PROVIDER, _embed_batch, add_pages, collection, delete_session,
                   reserve_daily, search)
from ingest import READERS, ingest

KB = "kb"
ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
# Vectors already computed, keyed by a hash of the passage text. Committed to the repo:
# a fresh server (Render forgets its disk) rebuilds the base with 0 API call, and after
# a document edit only the CHANGED passages are sent to Gemini again.
CACHE = ROOT / "kb_vectors.json"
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


def _key(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _load_cache():
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def rebuild():
    """Delete the knowledge base and index docs/ again. Unchanged passages reuse the cache."""
    start = time.time()
    delete_session(KB)
    cache, used, total, computed = _load_cache(), {}, 0, 0
    for path in sorted(DOCS.iterdir()):
        suffix = path.suffix.lower()
        if suffix not in READERS:
            continue
        if suffix == ".md":
            passages = markdown_passages(path)
            missing = [p for p in passages if _key(p["text"]) not in cache]
            if missing:
                if PROVIDER == "gemini":
                    reserve_daily(len(missing), "upload")
                for p, v in zip(missing, _embed_batch([p["text"] for p in missing])):
                    cache[_key(p["text"])] = [round(x, 6) for x in v]
                computed += len(missing)
            for p in passages:
                used[_key(p["text"])] = cache[_key(p["text"])]
            collection(KB).upsert(ids=[p["id"] for p in passages],
                                  documents=[p["text"] for p in passages],
                                  embeddings=[cache[_key(p["text"])] for p in passages],
                                  metadatas=[p["meta"] for p in passages])
            n = len(passages)
        else:
            pages, _ = ingest(path)
            n = add_pages(KB, pages)
        print(f"   {path.name:<16} {n} passages")
        total += n
    if computed or set(used) != set(cache):
        CACHE.write_text(json.dumps(used), encoding="utf-8")   # keep only the passages still in docs/
    print(f"Base de connaissances : {total} passages ({computed} nouveaux vecteurs) "
          f"en {time.time() - start:.1f} s")
    return total


if __name__ == "__main__":
    rebuild()
    for q in sys.argv[1:] or ["How much is standard delivery to France?",
                              "Puis-je retourner une bougie que j'ai déjà allumée ?",
                              "Combien coûte votre vase en céramique bleu ?"]:
        print(f"\nQ: {q}")
        for rank, h in enumerate(search(KB, q), start=1):
            print(f"  #{rank} {h['score']:.3f} | {h['text'].splitlines()[0]}")