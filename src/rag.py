"""Answer a customer question from the shop's documents, or say that the answer is not there.

The LLM returns JSON: {"status": "answered" | "not_found", "answer": "...", "sources": [1, 2]}
Then a CODE guard checks every number of the answer (prices, days, %): each one must be
written in the sources or in the question. If not -> status "unsupported": the agent will
hand over to a person instead of sending an invented price, delay or promise.

    uv run src/rag.py "How much is express delivery to Spain?"
"""
import json
import re
import sys

from index import EmbeddingUnavailable, search
from kb import KB
from llm import LLMUnavailable, chat

K = 4
PROMPT = """You are the customer support assistant of Velora Home, an online shop of home accessories.
Answer the customer's question using ONLY the sources below.

Rules:
- Answer in the same language as the question. Be friendly and short (at most 4 sentences).
- Cite the sources you use with their number in brackets, like [1].
- Never give a price, a delay, a percentage, a discount or a promise that is not written in the sources.
- If the sources do not contain the answer, or say that something is "on request" or "quoted",
  use status "not_found" and do not guess.

Sources:
{sources}

Question: {question}

Reply with JSON only, in this form:
{{"status": "answered" or "not_found", "answer": "your answer to the customer", "sources": [numbers of the sources used]}}"""

NUMBER = re.compile(r"\d+(?:[.,]\d+)?")


def numbers(text):
    """All numbers of a text, '6,90' and '6.90' counted the same; [1] citations ignored."""
    text = re.sub(r"\[\d+\]", " ", text)
    return {n.replace(",", ".").rstrip("0").rstrip(".") if "." in n.replace(",", ".") else n
            for n in NUMBER.findall(text)}


def unsupported_numbers(answer, sources_text, question):
    allowed = numbers(sources_text) | numbers(question)
    return sorted(numbers(answer) - allowed)


def parse(reply):
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
    match = re.search(r"\{.*\}", reply, re.S)
    data = json.loads(match.group(0)) if match else {}
    if data.get("status") not in ("answered", "not_found") or not isinstance(data.get("answer"), str):
        raise ValueError("JSON invalide")
    return data


def excerpt(text, size=300):
    """The passage without its [file > section] header, cut at a word boundary with "…"."""
    body = text.split("\n", 1)[-1].strip()
    if len(body) <= size:
        return body
    cut = body[:size].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:") + " …"


def label(meta):
    return f"{meta['source']} > {meta['section']}" if meta.get("section") else meta["source"]


def rag_answer(question):
    try:
        hits = search(KB, question, k=K)
    except EmbeddingUnavailable:
        return {"status": "error", "answer": "", "sources": [], "model": None}
    sources_text = "\n\n".join(f"[{i}] ({label(h['meta'])})\n{h['text']}" for i, h in enumerate(hits, 1))
    messages = [{"role": "user", "content": PROMPT.format(sources=sources_text, question=question)}]
    try:
        reply, model = chat(messages, response_format={"type": "json_object"})
        data = parse(reply)
    except LLMUnavailable:
        return {"status": "error", "answer": "", "sources": [], "model": None}
    except (ValueError, json.JSONDecodeError):
        return {"status": "error", "answer": "", "sources": [], "model": None}

    used = [n for n in data.get("sources", []) if isinstance(n, int) and 1 <= n <= len(hits)]
    result = {"status": data["status"], "answer": data["answer"].strip(), "model": model,
              "sources": [{"n": n, "label": label(hits[n - 1]["meta"]),
                           "excerpt": excerpt(hits[n - 1]["text"])} for n in used]}
    if result["status"] == "answered":
        bad = unsupported_numbers(result["answer"], sources_text, question)
        if bad:
            result.update(status="unsupported", invented=bad)
        elif not used:
            result["status"] = "unsupported"            # an answer without any source is not trusted
    return result


if __name__ == "__main__":
    for q in sys.argv[1:] or ["How much is express delivery to Spain?",
                              "Combien coûte votre vase en céramique bleu ?",
                              "What discount can you give me for 50 mugs?",
                              "Pouvez-vous me promettre un remboursement sous 24 heures ?"]:
        r = rag_answer(q)
        print(f"\nQ: {q}\n   [{r['status']}] {r['answer']}")
        if r.get("invented"):
            print(f"   chiffres absents des sources : {r['invented']}")
        for s in r["sources"]:
            print(f"   [{s['n']}] {s['label']}")