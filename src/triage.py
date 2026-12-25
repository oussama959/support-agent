"""Step 1 of the agent: decide what the customer wants BEFORE searching the documents.

    question -> search the documents (rag.py)
    human    -> the customer asks for a person            -> hand over
    upset    -> the customer is angry or very unhappy      -> hand over
    action   -> the customer asks us to DO something on an order (cancel, change, refund)
                                                         -> hand over (the agent cannot act)

Hybrid, like in phase 2: cheap rules first (no API call), the LLM only when no rule matched.
If the LLM fails, we fall back to "question": the customer still gets an answer.

    uv run src/triage.py            # checks the triage on eval/questions.jsonl
"""
import json
import re
from pathlib import Path

from llm import LLMUnavailable, chat

# "human" alone is clear; "agent", "someone", "personne" only count after "speak / talk / parler"
# ("Can someone else pick up my parcel?" is a question, not a request for a person).
HUMAN = re.compile(r"\b(human|humain|real person|vraie personne)\b|"
                   r"\b(speak|talk|chat|parler|discuter)\b.{0,25}\b(person|agent|someone|operator|"
                   r"personne|conseill\w*|quelqu'un)", re.I)
ORDER = re.compile(r"\bVH-\d{3,}\b", re.I)
ACTION_VERB = re.compile(r"\b(cancel|change|modify|refund|annul|modifi|rembours|chang)", re.I)

PROMPT = """You sort messages sent to the customer support of an online shop.
Message: {message}

Choose ONE intent:
- "question": the customer asks for information (prices, delivery, returns, policies...), even if they ask HOW to cancel or return something, or ask whether you can promise or guarantee something.
- "human": the customer asks to talk to a person.
- "upset": the customer is angry, insulting, or very unhappy (complaint with strong emotion). If the customer is angry, choose "upset" even if they also ask for a refund or another action.
- "action": the customer, calmly, asks the shop to DO something now on their own order (cancel it, change it, refund it).

Reply with JSON only: {{"intent": "...", "reason": "a few words"}}"""

INTENTS = ("question", "human", "upset", "action")


def triage(message):
    """Return (intent, how): how = "rule" or "llm" or "fallback"."""
    if HUMAN.search(message):
        return "human", "rule"
    if ORDER.search(message) and ACTION_VERB.search(message):
        return "action", "rule"
    try:
        reply, _ = chat([{"role": "user", "content": PROMPT.format(message=message)}],
                        response_format={"type": "json_object"})
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.S)
        intent = json.loads(re.search(r"\{.*\}", reply, re.S).group(0)).get("intent")
        if intent in INTENTS:
            return intent, "llm"
    except (LLMUnavailable, AttributeError, ValueError):
        pass
    return "question", "fallback"


if __name__ == "__main__":
    # Expected intent for each test question (handover_reason asked/upset/action -> that intent)
    expected = {"asked": "human", "upset": "upset", "action": "action"}
    path = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"
    ok = 0
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    for r in rows:
        want = expected.get(r["handover_reason"], "question")
        got, how = triage(r["question"])
        ok += got == want
        mark = "✅" if got == want else "❌"
        print(f"{mark} {r['id']:>2} {got:<9} ({how:<8}) attendu {want:<9} | {r['question'][:60]}")
    print(f"\nTriage : {ok}/{len(rows)} corrects")