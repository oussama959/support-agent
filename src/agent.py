"""The support agent: a small LangGraph graph.

    triage --question--> rag --answered--> END (answer + sources)
       |                  |
       |                  +--not_found / unsupported / error--> handover
       +--human / upset / action----------------------------> handover --> END

"handover" never invents anything: it says what happens next (team answers within
1 business day, from contact.md) and asks for contact details. The web page then shows
a small form; the request is sent to n8n (next step).

    uv run src/agent.py "How much is express delivery to Spain?"
    uv run src/agent.py --eval          # the 20 test questions, end to end
"""
import json
import re
import sys
import time
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from rag import rag_answer
from triage import triage


class State(TypedDict, total=False):
    message: str
    intent: str
    triage_by: str
    rag: dict
    reply: dict


FRENCH = re.compile(r"[éèêàùçôî]|\b(je|vous|mon|ma|mes|est|pour|une|des|livrez|combien|puis)\b", re.I)

# Texts of the handover. The delay and the hours come from docs/contact.md:
# if the shop changes them there, change them here too.
HANDOVER = {
    "human": {
        "en": "Of course. I'm passing your request to our team: they answer within 1 business day "
              "(Monday to Friday, 9 am to 6 pm, Paris time). Please leave your name and email below.",
        "fr": "Bien sûr. Je transmets votre demande à notre équipe : elle vous répond sous 1 jour ouvré "
              "(du lundi au vendredi, de 9 h à 18 h, heure de Paris). Laissez votre nom et votre e-mail ci-dessous."},
    "upset": {
        "en": "I'm really sorry about this, and I understand your frustration. I'm passing your request to "
              "our team right away: they answer within 1 business day. Please leave your name, email "
              "and order number below.",
        "fr": "Je suis vraiment désolé, et je comprends votre frustration. Je transmets votre demande à notre "
              "équipe tout de suite : elle vous répond sous 1 jour ouvré. Laissez votre nom, votre e-mail "
              "et votre numéro de commande ci-dessous."},
    "action": {
        "en": "I can't change orders myself, but our team can. Please leave your name, email and order "
              "number below: they answer within 1 business day.",
        "fr": "Je ne peux pas modifier les commandes moi-même, mais notre équipe peut le faire. Laissez votre "
              "nom, votre e-mail et votre numéro de commande ci-dessous : elle vous répond sous 1 jour ouvré."},
    "unknown": {
        "en": "I don't have this information in our documents, and I prefer not to guess. Our team can "
              "answer you within 1 business day: please leave your name and email below.",
        "fr": "Je n'ai pas cette information dans nos documents, et je préfère ne pas inventer. Notre équipe "
              "peut vous répondre sous 1 jour ouvré : laissez votre nom et votre e-mail ci-dessous."},
    "error": {
        "en": "Sorry, I'm having a technical problem right now. Leave your name and email below and our "
              "team will answer you within 1 business day.",
        "fr": "Désolé, je rencontre un problème technique en ce moment. Laissez votre nom et votre e-mail "
              "ci-dessous, et notre équipe vous répondra sous 1 jour ouvré."},
}


def lang(text):
    return "fr" if FRENCH.search(text) else "en"


# ---------- the 3 nodes ----------
def triage_node(state):
    intent, how = triage(state["message"])
    return {"intent": intent, "triage_by": how}


def rag_node(state):
    result = rag_answer(state["message"])
    reply = {"type": "answer", "text": result["answer"], "sources": result["sources"],
             "model": result.get("model")} if result["status"] == "answered" else None
    return {"rag": result, "reply": reply}


def handover_node(state):
    if state["intent"] in ("human", "upset", "action"):
        reason = state["intent"]
    elif state.get("rag", {}).get("status") == "error":
        reason = "error"
    else:
        reason = "unknown"                       # not_found or unsupported (invented number blocked)
    return {"reply": {"type": "handover", "reason": reason,
                      "text": HANDOVER[reason][lang(state["message"])], "sources": []}}


# ---------- the edges ----------
def after_triage(state):
    return "rag" if state["intent"] == "question" else "handover"


def after_rag(state):
    return END if state.get("reply") else "handover"


graph = StateGraph(State)
graph.add_node("triage", triage_node)
graph.add_node("rag", rag_node)
graph.add_node("handover", handover_node)
graph.add_edge(START, "triage")
graph.add_conditional_edges("triage", after_triage, ["rag", "handover"])
graph.add_conditional_edges("rag", after_rag, [END, "handover"])
graph.add_edge("handover", END)
agent = graph.compile()


def respond(message):
    """One customer message -> one reply. Never raises: the customer always gets an answer."""
    try:
        return agent.invoke({"message": message.strip()})["reply"]
    except Exception as e:                       # last safety net
        print(f"   [agent] erreur inattendue : {e!r}", flush=True)
        return {"type": "handover", "reason": "error", "text": HANDOVER["error"][lang(message)],
                "sources": []}


def evaluate():
    path = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    ok = 0
    for r in rows:
        reply = respond(r["question"])
        # French typography uses non-breaking spaces ("2\u00a0ans"): normalise before comparing
        text = re.sub(r"[\u00a0\u202f\s]+", " ", reply["text"]).replace("\u2019", "'").lower()
        if r["expected"] == "handover":
            good = reply["type"] == "handover"
        else:
            good = (reply["type"] == "answer"
                    and any(m.lower() in text for m in r["must_contain_any"])
                    and not any(m.lower() in text for m in r["must_not_contain"]))
        ok += good
        got = reply["type"] + (f"/{reply['reason']}" if reply["type"] == "handover" else "")
        print(f"{'✅' if good else '❌'} {r['id']:>2} {got:<18} attendu {r['expected']:<9} | {r['question'][:55]}")
        if not good:
            print(f"      -> {reply['text'][:160]}")
        time.sleep(5)                            # stay under Groq's free per-minute limit
    print(f"\nAgent : {ok}/{len(rows)} corrects")


if __name__ == "__main__":
    if sys.argv[1:] == ["--eval"]:
        evaluate()
    else:
        for m in sys.argv[1:] or ["How much is express delivery to Spain?", "Je veux parler à un conseiller"]:
            r = respond(m)
            print(f"\nQ: {m}\n   [{r['type']}{'/' + r['reason'] if r['type'] == 'handover' else ''}] {r['text']}")
            for s in r["sources"]:
                print(f"   [{s['n']}] {s['label']}")