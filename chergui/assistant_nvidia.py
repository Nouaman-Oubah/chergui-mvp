"""Alternative copilot backend: open models served by NVIDIA (build.nvidia.com).

NVIDIA's API is OpenAI-compatible, so this uses the `openai` package pointed at NVIDIA's endpoint.
It reuses the same system prompt and read-only SQL tools as the Claude backend (assistant.py).

.env:
    LLM_PROVIDER=nvidia
    NVIDIA_API_KEY=nvapi-...
    NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b     # optional; any NVIDIA model that supports tool calling
"""
from __future__ import annotations

import json
import os
from typing import Callable

from openai import OpenAI

from .assistant import SYSTEM_PROMPT, TOOLS, _execute

BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"

OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
    for t in TOOLS
]

EXTRA_RULES = """
Règles d'outil supplémentaires :
- Pour obtenir des données, appelle l'outil `run_sql` ; n'écris jamais de SQL dans ta réponse finale à la place d'un appel.
- Si une requête renvoie une erreur, corrige-la et réessaie.
- Ne réponds qu'après avoir lu les résultats des requêtes.
"""


def model_name() -> str:
    return os.environ.get("NVIDIA_MODEL") or DEFAULT_MODEL


def has_credentials() -> bool:
    return bool(os.environ.get("NVIDIA_API_KEY"))


def new_history() -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT + EXTRA_RULES}]


FINAL_NUDGE = ("Limite d'analyse atteinte. Réponds maintenant à ma question avec les résultats déjà obtenus, "
               "sans nouvel appel d'outil. Signale ce qui reste incertain.")


def chat(messages: list, on_tool: Callable[[str, dict, str], None] | None = None, max_steps: int = 12) -> tuple[str, list]:
    """Run one user turn. `messages` is the OpenAI-format history (system first), appended in place."""
    # Streaming on purpose: NVIDIA's free tier can queue requests for a long time, and on this
    # machine a long blocking (non-streamed) read crashed the interpreter once DuckDB was loaded.
    client = OpenAI(base_url=BASE_URL, api_key=os.environ["NVIDIA_API_KEY"], timeout=180, max_retries=1)
    for step in range(max_steps + 1):
        final = step == max_steps
        if final:   # out of steps: ask for an answer from what was found instead of giving up
            messages.append({"role": "user", "content": FINAL_NUDGE})
        stream = client.chat.completions.create(
            model=model_name(), messages=messages, tools=OPENAI_TOOLS, tool_choice="none" if final else "auto",
            temperature=0.2, max_tokens=6000, stream=True,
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
        calls = [dict(c, id=c["id"] or f"call_{i}") for i, c in sorted(calls.items())]
        if final:   # ignore any tool call on the forced final answer, so the history stays valid
            calls = []
        entry = {"role": "assistant", "content": content}
        if calls:
            entry["tool_calls"] = [{"id": c["id"], "type": "function",
                                    "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                   for c in calls]
        messages.append(entry)
        if not calls:
            if finish == "length" and not content.strip():
                return "La réponse a été coupée (limite de longueur du modèle). Reformulez plus précisément.", messages
            return (content or "(pas de réponse)").strip(), messages
        for c in calls:
            try:
                args = json.loads(c["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
                out = _execute(c["name"], args)
            except (json.JSONDecodeError, ValueError) as e:
                args, out = {}, json.dumps({"error": f"Arguments JSON invalides : {e}"})
            if on_tool:
                on_tool(c["name"], args, out)
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": out})
    return "J'ai atteint la limite d'étapes d'analyse ; reformulez ou précisez la question.", messages
