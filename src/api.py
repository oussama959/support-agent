"""Velora Home support agent - API.

    POST /api/chat      {"message": "..."}                          -> answer or handover
    POST /api/handover  {"name", "email", "order", "message", "reason", "lang"} -> n8n
    POST /api/feedback  {"vote": "up" | "down", "question", "answer", "lang"}   -> n8n
    GET  /api/health
    /                   the chat page (static/index.html)

    uv run python -m uvicorn api:app --app-dir src --port 8000
"""
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import respond
from index import collection
from kb import KB, rebuild
from notify import retry_pending, send_handover

if collection(KB).count() == 0:              # fresh server: index docs/ once
    rebuild()
retry_pending()                              # requests that n8n missed before a restart

app = FastAPI(title="Velora Home - Support agent")
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
REASONS = {"human", "upset", "action", "unknown", "error"}


class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


class Handover(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    email: str = Field(max_length=200)
    order: str = Field(default="", max_length=30)
    message: str = Field(default="", max_length=1000)     # the customer's question
    reason: str = "human"
    lang: str = "en"


@app.get("/api/health")
def health():
    return {"status": "ok", "kb_passages": collection(KB).count()}


@app.post("/api/chat")
def chat(body: Chat):
    return respond(body.message)


@app.post("/api/handover")
def handover(body: Handover):
    email = body.email.strip()
    if not EMAIL.match(email):
        raise HTTPException(400, "Adresse e-mail invalide." if body.lang == "fr" else "Invalid email address.")
    request = {"reason": body.reason if body.reason in REASONS else "human",
               "name": body.name.strip(), "email": email, "order": body.order.strip(),
               "message": body.message.strip(), "lang": "fr" if body.lang == "fr" else "en"}
    sent = send_handover(request)            # True or False: the customer is told the same thing
    if sent is None:                         # public demo without n8n: say so honestly
        text = ("Démo : dans la version réelle, votre demande serait enregistrée dans Google Sheets et "
                "la boutique serait prévenue par e-mail. Rien n'a été envoyé ni conservé."
                if request["lang"] == "fr" else
                "Demo: in the real version, your request would be saved to Google Sheets and the shop "
                "notified by email. Nothing was sent or stored.")
        return {"ok": True, "text": text, "demo": True}
    text = ("Merci, votre demande est transmise. Notre équipe vous répond sous 1 jour ouvré."
            if request["lang"] == "fr" else
            "Thank you, your request has been passed on. Our team will answer within 1 business day.")
    return {"ok": True, "text": text}


class Feedback(BaseModel):
    vote: str
    question: str = Field(max_length=1000)
    answer: str = Field(default="", max_length=2000)
    lang: str = "en"


@app.post("/api/feedback")
def feedback(body: Feedback):
    """👍 / 👎 under an answer -> a row in the same Google Sheet (reason feedback-up / feedback-down).
    The bad answers become new test questions: that is how the agent improves over time."""
    vote = "up" if body.vote == "up" else "down"
    send_handover({"reason": f"feedback-{vote}", "name": "", "email": "", "order": "",
                   "message": f"Q: {body.question.strip()}\nA: {body.answer.strip()[:500]}",
                   "lang": "fr" if body.lang == "fr" else "en"})
    return {"ok": True}


# Last: the chat page. Mounted after the /api routes so it does not hide them.
app.mount("/", StaticFiles(directory=Path(__file__).resolve().parent.parent / "static", html=True), name="ui")