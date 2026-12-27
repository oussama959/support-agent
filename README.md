# Velora Home - AI Support Agent

An AI customer-support agent for an online shop: it answers routine questions from the shop's
own documents (with sources), never invents prices or promises, and hands difficult cases over
to a person, with each request recorded in Google Sheets and the shop notified by email (n8n).

**Live demo:** https://support-agent-wjm5.onrender.com
(free hosting: after 15 minutes without visitors the server sleeps, so the first visit can take about a minute)

> Velora Home is a **fictional** shop created for this portfolio. In the public demo, n8n is not
> connected: the contact form shows a demo message and nothing is sent or stored.
> The n8n part is shown below (workflow, screenshots, export).

![Chat](docs-assets/chat.png)

## What it does

| Requirement | How |
|---|---|
| Accurate answers from the shop's documents | RAG on the shop's Markdown documents, split by section; every answer cites its sources, which the customer can open |
| Never invent prices, policies or promises | 1) the LLM must answer only from the sources, or say "not found"; 2) a **code guard** checks every number of the answer (price, delay, %): if one is not in the sources, the answer is blocked and the request goes to a person |
| Hand over to a person when needed | when the customer **asks for a person**, is **upset**, asks for an **action** on an order, or when the answer is **not in the documents** (or "quoted on request") |
| Record each request and notify the shop | n8n: Webhook (secret header) → Google Sheets → Gmail |
| A failed step never leaves the customer without a reply | fallback LLM, retries, a waiting list for requests n8n could not receive, a polite message on any error |
| Improve over time | 👍 / 👎 under each answer are saved to the same sheet; bad answers become new test questions |
| Web chat for desktop and mobile | a single HTML page, no framework, French and English |

## How it works

```mermaid
flowchart LR
    Q[Customer message] --> T{Triage<br/>rules + LLM}
    T -->|question| R[Search the documents<br/>Gemini embeddings + Chroma]
    R --> L[LLM on Groq<br/>JSON: answered / not_found]
    L --> G{Number guard<br/>every number in the sources?}
    G -->|yes| A[Answer + sources + 👍/👎]
    G -->|no| H
    L -->|not_found| H
    T -->|human / upset / action| H[Handover message<br/>+ contact form]
    H --> N[n8n webhook] --> S[(Google Sheets)] --> I{Real request?}
    I -->|yes| M[Gmail notification]
    I -->|feedback| X[No email]
```

The agent is a small **LangGraph** graph with 3 nodes (`triage`, `rag`, `handover`).
Triage is hybrid: cheap rules first (no API call), the LLM only when no rule matched.

## Tested on real sample questions

`eval/questions.jsonl`: 20 questions in English and French, each with the expected behaviour.

| Group | Questions | Result |
|---|---|---|
| Answers from the documents (prices, delays, returns, payment, warranty...) | 14 | 14/14 |
| Handover: asks for a person, upset, discount on 50 items (quoted), unknown product, cancel an order | 5 | 5/5 |
| Trap: "Can you promise a refund within 24 hours?" (the policy says 10 business days) | 1 | 1/1 |
| **Triage alone** | 20 | **20/20** |
| **Agent end to end** | 20 | **20/20** |

```bash
uv run src/triage.py          # triage only
uv run src/agent.py --eval    # end to end
```

## The n8n automation

![n8n workflow](docs-assets/n8n-workflow.png)

- **Webhook** protected by a secret header (`X-Webhook-Secret`): without it, n8n answers 403.
- It answers **only when the row is written** (Respond: When Last Node Finishes), so the API knows when a request was really saved.
- **Google Sheets: Append or Update Row, matched on `id`.** Each request has a unique id that is kept when the API retries it: sending the same request twice updates the same row instead of creating a duplicate.
- **If** the request is real (not a 👍/👎), **Gmail** notifies the shop. Both Sheets and Gmail retry 3 times; an email error never blocks the record.
- The exported workflow is in [`n8n/velora-support-handover.json`](n8n/velora-support-handover.json)
  (import it in n8n, then connect your own Google credentials and secret).

**Outage test:** with n8n stopped, the customer still gets the confirmation, the request is kept in
`data/pending_handovers.jsonl`, and it is sent automatically as soon as n8n is back.

![Google Sheet](docs-assets/sheet.png)

## Update the documents (for the shop owner)

1. Edit or replace the Markdown files in `docs/` (one `## Section` per topic works best).
2. Run `uv run src/kb.py`: only the passages that changed are sent to the embedding API.
3. Commit `docs/` and `kb_vectors.json`, then redeploy.

If you change the opening hours or the response time in `docs/contact.md`, change them in the
handover texts of `src/agent.py` too.

## Run it locally

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), a free [Groq](https://console.groq.com) key,
a free [Gemini](https://aistudio.google.com/apikey) key, and optionally n8n (Docker).

```bash
git clone https://github.com/oussama959/support-agent.git
cd support-agent
uv sync
```

`.env` (never commit it):

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_groq_key
LLM_MODEL=qwen/qwen3.8-27b
LLM_FALLBACK_MODEL=openai/gpt-oss-120b
EMBED_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
EMBED_API_KEY=your_gemini_key
# optional: without these two lines, the contact form runs in demo mode
N8N_WEBHOOK_URL=http://localhost:5678/webhook/support-handover
N8N_WEBHOOK_SECRET=your_secret
```

```bash
uv run python -m uvicorn api:app --app-dir src --port 8000
# open http://localhost:8000
```

Any OpenAI-compatible provider works (OpenAI, Claude through a compatible endpoint, Ollama...):
change `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

Docker: `docker build -t support-agent .` then
`docker run --rm --env-file .env --memory=512m -p 8000:8000 support-agent` (about 190 MB of RAM).

## Project structure

```
docs/                 the shop's documents (the knowledge base)
kb_vectors.json       pre-computed vectors of docs/, keyed by a hash of each passage
src/kb.py             split docs/ by section, index them (incremental)
src/triage.py         question / human / upset / action (rules + LLM)
src/rag.py            search, answer in JSON, number guard
src/agent.py          the LangGraph graph, handover texts, evaluation
src/notify.py         send to n8n with retries, waiting list, unique id
src/api.py            FastAPI: /api/chat, /api/handover, /api/feedback
src/llm.py            OpenAI-compatible client: retries, fallback model, timeouts
src/index.py          embeddings (Gemini), quota limiter, Chroma
static/index.html     the chat page
n8n/                  the exported n8n workflow
eval/questions.jsonl  the 20 test questions
```

## Limitations

- **One question at a time:** the agent does not use the previous messages of the conversation yet.
- **Language:** a simple detector chooses between French and English for the fixed texts.
- **Free tiers:** Groq and Gemini free limits; the first visit after a pause is slow.
- **Third-party APIs:** messages go to Groq and Google. A production version for a client would use
  paid plans with data-processing terms (GDPR), or models hosted on the client's servers.
- **Google OAuth in testing mode** (n8n on a personal account) must be reconnected every 7 days;
  a client would use their own Google account and a published app.
