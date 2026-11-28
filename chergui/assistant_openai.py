"""Copilot backends for OpenAI-compatible APIs: NVIDIA (build.nvidia.com) and Groq (console.groq.com).

Both use the `openai` package pointed at the provider's endpoint, with the same system prompt and
read-only SQL tools as the Claude backend (assistant.py).

.env:
    LLM_PROVIDER=groq            # or: nvidia
    GROQ_API_KEY=gsk_...
    GROQ_MODEL=openai/gpt-oss-120b                     # optional
    NVIDIA_API_KEY=nvapi-...
    NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b     # optional
"""
from __future__ import annotations

import json
import os
from typing import Callable

from openai import OpenAI

from .assistant import SYSTEM_PROMPT, TOOLS, _execute

PROVIDERS = {
    "nvidia": {"label": "NVIDIA", "base_url": "https://integrate.api.nvidia.com/v1",
               "key_env": "NVIDIA_API_KEY", "model_env": "NVIDIA_MODEL",
               "default_model": "nvidia/nemotron-3-ultra-550b-a55b", "max_tokens": 6000},
    "groq": {"label": "Groq", "base_url": "https://api.groq.com/openai/v1",
             "key_env": "GROQ_API_KEY", "model_env": "GROQ_MODEL",
             "default_model": "openai/gpt-oss-120b", "max_tokens": 4000},
}

# Groq's free tier has low tokens-per-minute limits: keep each tool result small.
MAX_TOOL_CHARS = 12000

OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]

EXTRA_RULES = """
Règles d'outil supplémentaires :
- Pour obtenir des données Chergui, appelle l'outil `run_sql` ; n'écris jamais de SQL dans ta réponse finale à la place d'un appel.
- Si une requête renvoie une erreur, corrige-la et réessaie.
- Pour une question sur Chergui, ne réponds qu'après avoir lu les résultats des requêtes.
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


def _cap(out: str) -> str:
    if len(out) <= MAX_TOOL_CHARS:
        return out
    return out[:MAX_TOOL_CHARS] + "\n… [résultat tronqué : agrège davantage dans SQL ou ajoute LIMIT]"


def chat(messages: list, provider: str, on_tool: Callable[[str, dict, str], None] | None = None,
         max_steps: int = 12) -> tuple[str, list]:
    """Run one user turn. `messages` is the OpenAI-format history (system first), appended in place."""
    c = _cfg(provider)
    # Streaming on purpose: free tiers can queue requests for a long time, and on this machine a
    # long blocking (non-streamed) read crashed the interpreter once DuckDB was loaded.
    client = OpenAI(base_url=c["base_url"], api_key=os.environ[c["key_env"]], timeout=180, max_retries=1)
    for step in range(max_steps + 1):
        final = step == max_steps
        if final:   # out of steps: ask for an answer from what was found instead of giving up
            messages.append({"role": "user", "content": FINAL_NUDGE})
        stream = client.chat.completions.create(
            model=model_name(provider), messages=messages, tools=OPENAI_TOOLS,
            tool_choice="none" if final else "auto",
            temperature=0.2, max_tokens=c["max_tokens"], stream=True,
        )
        text, calls, finish = [], {}, None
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
        content = "".join(text)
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
            messages.append({"role": "tool", "tool_call_id": t["id"], "content": _cap(out)})
    return "J'ai atteint la limite d'étapes d'analyse ; reformulez ou précisez la question.", messages
