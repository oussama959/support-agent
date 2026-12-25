"""Velora Home support agent - API.

    POST /api/chat      {"message": "..."}                          -> answer or handover
    POST /api/handover  {"name", "email", "order", "message", "reason", "lang"} -> n8n
    GET  /api/health

    uv run python -m uvicorn api:app --app-dir src --port 8000
"""
import re

from fastapi import FastAPI, HTTPException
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
    send_handover(request)                   # True or False: the customer is told the same thing
    text = ("Merci, votre demande est transmise. Notre équipe vous répond sous 1 jour ouvré."
            if request["lang"] == "fr" else
            "Thank you, your request has been passed on. Our team will answer within 1 business day.")
    return {"ok": True, "text": text}