"""Client Ollama minimal (chat + appel d'outils). Tout tourne en local sauf si l'on choisit un modèle ':cloud'."""
from __future__ import annotations

import os
import time

import requests

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("DEMO_MODEL", "qwen3:4b-instruct-2507-q4_K_M")
NUM_CTX = int(os.environ.get("DEMO_NUM_CTX", "8192"))  # Ollama tronque silencieusement au-delà du défaut (2-4k)


def models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA}/api/tags", timeout=5)
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []


def chat(messages: list[dict], model: str | None = None, tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 700, fmt: dict | str | None = None) -> dict:
    body = {
        "model": model or DEFAULT_MODEL,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "repeat_penalty": 1.05, "num_ctx": NUM_CTX, "num_predict": max_tokens},
        "keep_alive": "20m",
    }
    if tools:
        body["tools"] = tools
    if fmt:
        body["format"] = fmt
    t0 = time.time()
    r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=600)
    r.raise_for_status()
    j = r.json()
    m = j["message"]
    return {
        "content": (m.get("content") or "").strip(),
        "tool_calls": m.get("tool_calls") or [],
        "prompt_tokens": j.get("prompt_eval_count", 0),
        "completion_tokens": j.get("eval_count", 0),
        "seconds": round(time.time() - t0, 2),
        "model": body["model"],
    }
