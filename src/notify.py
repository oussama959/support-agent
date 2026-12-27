"""Send a handover request (customer contact) to the n8n webhook -> Google Sheets + email.

If n8n does not answer (stopped, network error, wrong secret), the request is NOT lost:
it is written to data/pending_handovers.jsonl and sent again later (retry_pending()).
The customer always gets the same confirmation: a failed step never shows up on their side.
"""
import json
import os
import time
import uuid
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()
URL = os.getenv("N8N_WEBHOOK_URL")
SECRET = os.getenv("N8N_WEBHOOK_SECRET", "")
PENDING = Path(__file__).resolve().parent.parent / "data" / "pending_handovers.jsonl"


def _post(request):
    if not URL:
        raise RuntimeError("N8N_WEBHOOK_URL manquant dans .env")
    r = httpx.post(URL, json=request, headers={"X-Webhook-Secret": SECRET}, timeout=30)
    r.raise_for_status()                         # 403 (bad secret), 404 (not published), 5xx...


def _save_pending(request):
    PENDING.parent.mkdir(parents=True, exist_ok=True)
    with PENDING.open("a", encoding="utf-8") as f:
        f.write(json.dumps(request, ensure_ascii=False) + "\n")


def send_handover(request):
    """Return True if n8n got it now, False if it was saved to be sent later,
    None in demo mode (N8N_WEBHOOK_URL not set: nothing is sent, nothing is kept).

    Each request gets a unique id, kept when it is retried or saved for later. n8n writes it
    with "Append or Update Row" matched on the id column: sending the same request twice
    updates the same row instead of creating a duplicate (the operation is idempotent).
    """
    request.setdefault("id", uuid.uuid4().hex[:12])
    if not URL:                                  # public demo: no n8n behind it
        print(f"   [notify] mode démo (pas de N8N_WEBHOOK_URL) : demande {request['id']} non envoyée",
              flush=True)
        return None
    for attempt in range(2):
        try:
            _post(request)
            retry_pending()                      # n8n works again: empty the waiting list too
            return True
        except (httpx.HTTPError, RuntimeError) as e:
            print(f"   [notify] échec d'envoi à n8n ({type(e).__name__}: {e})", flush=True)
            time.sleep(1)
    _save_pending(request)
    print(f"   [notify] demande gardée dans {PENDING.name}, elle sera renvoyée plus tard", flush=True)
    return False


def retry_pending():
    """Send again the requests that n8n missed. Keep the ones that still fail."""
    if not URL or not PENDING.exists():
        return 0
    lines = [l for l in PENDING.read_text(encoding="utf-8").splitlines() if l.strip()]
    still, sent = [], 0
    for line in lines:
        try:
            _post(json.loads(line))
            sent += 1
        except (httpx.HTTPError, RuntimeError, json.JSONDecodeError):
            still.append(line)
    PENDING.write_text("".join(l + "\n" for l in still), encoding="utf-8")
    if sent:
        print(f"   [notify] {sent} demande(s) en attente renvoyée(s) à n8n", flush=True)
    return sent


if __name__ == "__main__":
    ok = send_handover({"reason": "human", "name": "Test notify.py", "email": "test@example.com",
                        "order": "", "message": "Test depuis Python", "lang": "fr"})
    print("envoyé à n8n" if ok else "n8n indisponible : demande gardée en attente")