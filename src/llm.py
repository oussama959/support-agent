"""One place to talk to the LLM. Provider, model and key come from .env, so changing
provider (Groq, Ollama, OpenAI...) never requires touching the code."""
import os
import time

from dotenv import load_dotenv
from openai import (APIConnectionError, APITimeoutError, InternalServerError, NotFoundError,
                    OpenAI, RateLimitError)

load_dotenv()

client = OpenAI(base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
                api_key=os.getenv("LLM_API_KEY", "missing-key"), timeout=30, max_retries=0)
MODELS = [m for m in (os.getenv("LLM_MODEL"), os.getenv("LLM_FALLBACK_MODEL")) if m]


class LLMUnavailable(Exception):
    """Raised when no model answered: the app shows a clean message instead of crashing."""


def _seconds(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def chat(messages, temperature=0, retries=3, **options):
    """Try the main model, wait and retry on 429 (rate limit), then switch to the fallback.
    A network or server error (5xx) also moves on: a failed call must never crash the agent.
    options: passed to the API, e.g. response_format={"type": "json_object"}."""
    for model in MODELS:
        for attempt in range(retries):
            try:
                reply = client.chat.completions.create(model=model, messages=messages,
                                                       temperature=temperature, **options)
                return reply.choices[0].message.content, model
            except RateLimitError as e:
                # Groq says how long to wait (header retry-after). A short wait (<= 10 s) is worth it:
                # the model is free again just after. A long one: switch to the fallback model.
                retry_after = _seconds(e.response.headers.get("retry-after") if e.response else None)
                wait = retry_after if retry_after is not None else 2 ** attempt
                if wait > 10:
                    print(f"   [llm] {model} saturé ({wait:.0f} s d'attente) -> modèle suivant")
                    break
                print(f"   [llm] limite atteinte sur {model}, nouvel essai dans {wait:.0f} s")
                time.sleep(wait)
            except (APIConnectionError, APITimeoutError, InternalServerError) as e:
                print(f"   [llm] erreur {type(e).__name__} sur {model}, nouvel essai")
                time.sleep(1)
            except NotFoundError:
                print(f"   [llm] modèle {model} introuvable, on passe au suivant")
                break
    raise LLMUnavailable("Le service d'IA est momentanément saturé. Réessayez dans une minute.")


if __name__ == "__main__":
    text, model = chat([{"role": "user", "content": "Dis bonjour en une phrase."}])
    print(f"({model}) {text}")