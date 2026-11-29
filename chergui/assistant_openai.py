"""Copilot backends for OpenAI-compatible APIs: NVIDIA (build.nvidia.com) and Groq (console.groq.com).

Both use the `openai` package pointed at the provider's endpoint, with the same system prompt and
read-only SQL tools as the Claude backend (assistant.py).

.env:
    LLM_PROVIDER=groq            # or: nvidia
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=qwen/qwen3.8-27b                        # optional
    NVIDIA_API_KEY=nvapi-...
    NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b     # optional
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Callable

from openai import APIError, OpenAI, RateLimitError

from .assistant import SYSTEM_PROMPT, TOOLS, _execute

PROVIDERS = {
    "nvidia": {"label": "NVIDIA", "base_url": "https://integrate.api.nvidia.com/v1",
               "key_env": "NVIDIA_API_KEY", "model_env": "NVIDIA_MODEL",
               "default_model": "nvidia/nemotron-3-ultra-550b-a55b", "max_tokens": 6000,
               "max_tool_chars": 12000, "context_chars": None, "max_steps": 12},
    # Groq's free tier allows about 7,000-8,000 tokens per minute AND per request, and every step
    # resends the whole conversation. So: small tool results, older results shortened to keep each
    # request under budget (context_chars, ~3 characters per token), and wait-and-retry on 429.
    # qwen3.8-27b gave the most grounded answers in tests; gpt-oss-120b invented explanations.
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model_env": "GROQ_MODEL",
             "default_model": "qwen/qwen3.8-27b", "max_tokens": 2500,
             "max_tool_chars": 3000, "context_chars": 10000, "max_steps": 8},
}

RATE_LIMIT_RETRIES = 6

OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]

EXTRA_RULES = """
Règles d'outil supplémentaires :
- Pour obtenir des données Chergui, appelle l'outil `run_sql` ; n'écris jamais de SQL dans ta réponse finale à la place d'un appel.
- Les tables et colonnes principales sont décrites plus haut : écris directement la requête. N'appelle `describe_tables`
  que si une colonne te manque, avec un filtre précis (ex. 'feedback'), et jamais deux fois pour la même table.
- Agrège dans SQL (GROUP BY, LIMIT) pour obtenir peu de lignes.
- silver.feedback a déjà les colonnes depot et region : ne la joins jamais aux ventes (cela multiplie les lignes).
- « Ce mois », « had chhar », « this month » = le mois de la date du jour.
- Le mois en cours est incomplet (données jusqu'à la veille) : compare-le aux mêmes jours du mois de référence,
  jamais à un mois complet.
- Si une requête renvoie une erreur, corrige-la et réessaie.
- Pour une question sur Chergui, ne réponds qu'après avoir lu les résultats des requêtes.
- RÈGLE ABSOLUE : chaque chiffre Chergui de ta réponse doit figurer dans un résultat de `run_sql` reçu dans cette
  conversation. Si tu veux expliquer un « pourquoi », lance d'abord les requêtes correspondantes (réclamations, stocks,
  clients…). Sans requête, ne donne aucun chiffre : écris « à vérifier » ou propose la question suivante à poser.
- Réponds dans la même écriture que l'utilisateur : darija en lettres latines (ex. « chno kayn ») → réponse en darija
  en lettres latines ; darija ou arabe en lettres arabes → lettres arabes.
"""

FINAL_NUDGE = ("Limite d'analyse atteinte. Réponds maintenant à ma question avec les résultats déjà obtenus, "
               "sans nouvel appel d'outil. Signale ce qui reste incertain.")


def _cfg(provider: str) -> dict:
    return PROVIDERS[provider]


def label(provider: str) -> str:
    return _cfg(provider)["label"]


def key_env(provider: str) -> str:
    return _cfg(provider)["key_env"]


def model_name(provider: str) -> str:
    c = _cfg(provider)
    return os.environ.get(c["model_env"]) or c["default_model"]


def has_credentials(provider: str) -> bool:
    return bool(os.environ.get(key_env(provider)))


def new_history() -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT + EXTRA_RULES}]


def _cap(out: str, limit: int) -> str:
    if len(out) <= limit:
        return out
    return out[:limit] + "\n… [résultat tronqué : agrège davantage dans SQL ou ajoute LIMIT]"


def _fit(messages: list, budget: int | None) -> list:
    """Copy of the history whose older tool results are shortened until it fits `budget` characters.

    The full results stay in `messages`; only what is sent is shortened. Newest results are kept longest.
    """
    if not budget:
        return messages
    size = lambda ms: sum(len(m.get("content") or "") + len(json.dumps(m.get("tool_calls", ""))) for m in ms)
    out = [dict(m) for m in messages]
    tool_idx = [i for i, m in enumerate(out) if m["role"] == "tool"]
    for keep in (600, 200):
        for i in tool_idx[:-1] + tool_idx[-1:]:   # oldest first; the newest last
            if size(out) <= budget:
                return out
            if len(out[i]["content"]) > keep:
                out[i]["content"] = out[i]["content"][:keep] + " … [résultat abrégé, déjà lu]"
    # Still too long (many earlier questions): drop the oldest whole questions, keep the system prompt.
    # Never cut into the current question (the last user message that is not the final nudge).
    while size(out) > budget:
        users = [i for i, m in enumerate(out) if i > 0 and m["role"] == "user" and m["content"] != FINAL_NUDGE]
        if len(users) < 2:
            break
        out = [out[0]] + out[users[1]:]
    return out


def _complete(client: OpenAI, provider: str, c: dict, messages: list, final: bool) -> tuple[str, dict, str | None]:
    """One streamed completion. Returns (text, tool calls keyed by index, finish reason)."""
    text, calls, finish = [], {}, None
    with client.chat.completions.create(
        model=model_name(provider), messages=_fit(messages, c["context_chars"]), tools=OPENAI_TOOLS,
        tool_choice="none" if final else "auto",
        temperature=0.2, max_tokens=c["max_tokens"], stream=True,
    ) as stream:
        for chunk in stream:
            if not chunk.choices:
                continue
            ch = chunk.choices[0]
            finish = ch.finish_reason or finish
            d = ch.delta
            if d.content:
                text.append(d.content)
            for tc in d.tool_calls or []:   # tool calls arrive in pieces, keyed by index
                slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                if tc.id:
                    slot["id"] = tc.id
                if tc.function and tc.function.name:
                    slot["name"] = tc.function.name
                if tc.function and tc.function.arguments:
                    slot["arguments"] += tc.function.arguments
    return "".join(text), calls, finish


def _complete_with_retry(client: OpenAI, provider: str, c: dict, messages: list, final: bool):
    """Retries rate limits (waiting as long as the server asks) and gpt-oss's invalid tool calls."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        try:
            return _complete(client, provider, c, messages, final)
        except RateLimitError as e:
            if attempt == RATE_LIMIT_RETRIES:
                raise
            m = re.search(r"try again in ([\d.]+)\s*(ms|s)", str(e))
            wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 5.0
            time.sleep(min(wait + 0.5, 30))
        except APIError as e:
            # gpt-oss sometimes calls a tool that does not exist (e.g. "commentary") and Groq
            # rejects the whole response; the same request usually succeeds on a retry.
            if "tool call validation failed" not in str(e).lower() or attempt >= 2:
                raise


def chat(messages: list, provider: str, on_tool: Callable[[str, dict, str], None] | None = None,
         max_steps: int | None = None) -> tuple[str, list]:
    """Run one user turn. `messages` is the OpenAI-format history (system first), appended in place."""
    c = _cfg(provider)
    max_steps = max_steps or c["max_steps"]
    # Streaming on purpose: free tiers can queue requests for a long time, and on this machine a
    # long blocking (non-streamed) read crashed the interpreter once DuckDB was loaded.
    client = OpenAI(base_url=c["base_url"], api_key=os.environ[c["key_env"]], timeout=180,
                    max_retries=1)   # rate limits are retried in _complete_with_retry
    for step in range(max_steps + 1):
        final = step == max_steps
        if final:   # out of steps: ask for an answer from what was found instead of giving up
            messages.append({"role": "user", "content": FINAL_NUDGE})
        content, calls, finish = _complete_with_retry(client, provider, c, messages, final)
        calls = [dict(c_, id=c_["id"] or f"call_{i}") for i, c_ in sorted(calls.items())]
        if final:   # ignore any tool call on the forced final answer, so the history stays valid
            calls = []
        entry = {"role": "assistant", "content": content}
        if calls:
            entry["tool_calls"] = [{"id": t["id"], "type": "function",
                                    "function": {"name": t["name"], "arguments": t["arguments"] or "{}"}}
                                   for t in calls]
        messages.append(entry)
        if not calls:
            if finish == "length" and not content.strip():
                return "La réponse a été coupée (limite de longueur du modèle). Reformulez plus précisément.", messages
            return (content or "(pas de réponse)").strip(), messages
        for t in calls:
            try:
                args = json.loads(t["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
                out = _execute(t["name"], args)
            except (json.JSONDecodeError, ValueError) as e:
                args, out = {}, json.dumps({"error": f"Arguments JSON invalides : {e}"})
            if on_tool:
                on_tool(t["name"], args, out)
            messages.append({"role": "tool", "tool_call_id": t["id"], "content": _cap(out, c["max_tool_chars"])})
    return "J'ai atteint la limite d'étapes d'analyse ; reformulez ou précisez la question.", messages
