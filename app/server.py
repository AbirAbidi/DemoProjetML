"""API FastAPI + page unique. Lancer : python -m uvicorn app.server:app --port 8000"""
from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from . import agent as ag, evalkit, llm, rag

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="Démo RAG & Agentic AI")
AGENT_TOOLS = {"agent": ["calculatrice"], "agent_rag": ["rechercher_documents", "lire_article", "calculatrice"]}


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/api/info")
def info():
    ix = rag.get_index()
    return {"models": llm.models(), "default_model": llm.DEFAULT_MODEL, "n_articles": len(ix.articles),
            "n_chunks": len(ix.chunks), "docs": sorted({a["doc"] for a in ix.articles.values()}),
            "questions": evalkit.questions()}


class Q(BaseModel):
    question: str
    mode: str = "hybride"
    k: int = 5
    model: str | None = None
    temperature: float = 0.0
    generate: bool = True


@app.post("/api/search")
def search(q: Q):
    """Récupération seule, pour comparer BM25 / dense / hybride (aucun LLM)."""
    ix = rag.get_index()
    t0 = time.time()
    res = {m: ix.search(q.question, m, q.k) for m in ("bm25", "dense", "hybride")}
    return {"results": res, "seconds": round(time.time() - t0, 2)}


@app.post("/api/rag")
def rag_answer(q: Q):
    ix = rag.get_index()
    t0 = time.time()
    hits = ix.search(q.question, q.mode, q.k)
    t_ret = round(time.time() - t0, 2)
    msgs = rag.build_prompt(q.question, hits)
    out = {"hits": hits, "prompt": msgs, "retrieval_seconds": t_ret, "answer": None}
    if q.generate:
        r = llm.chat(msgs, model=q.model, temperature=q.temperature)
        out.update(answer=r["content"], prompt_tokens=r["prompt_tokens"], completion_tokens=r["completion_tokens"],
                   seconds=round(time.time() - t0, 2), model=r["model"])
    return out


@app.post("/api/llm")
def llm_only(q: Q):
    r = llm.chat([{"role": "system", "content": "Réponds en français, de façon concise et précise."},
                  {"role": "user", "content": q.question}], model=q.model, temperature=q.temperature)
    return {"answer": r["content"], "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
            "seconds": r["seconds"], "model": r["model"]}


def _sse(events):
    for e in events:
        yield f"data: {json.dumps(e, ensure_ascii=False)}\n\n"


@app.get("/api/agent/stream")
def agent_stream(question: str, kind: str = "agent_rag", model: str | None = None, temperature: float = 0.0,
                 max_steps: int = 6):
    if kind not in AGENT_TOOLS:
        raise HTTPException(400, "kind inconnu")

    def gen():
        try:
            yield from _sse(ag.run_agent(question, AGENT_TOOLS[kind], model=model or None, temperature=temperature,
                                         max_steps=min(max_steps, 8)))
        except Exception as ex:
            yield from _sse([{"type": "error", "message": str(ex)}])
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/compare/stream")
def compare_stream(question: str, model: str | None = None, temperature: float = 0.0):
    """Exécute les 4 systèmes l'un après l'autre et renvoie chaque résultat dès qu'il est prêt."""
    import eval_run

    qmatch = next((x for x in evalkit.questions() if x["question"].strip() == question.strip()), None)

    def gen():
        for system in ("llm", "rag", "agent", "agent_rag"):
            yield f"data: {json.dumps({'type': 'start', 'system': system})}\n\n"
            try:
                r = eval_run.run_system(system, question, model or llm.DEFAULT_MODEL, temperature)
                r["ok"] = evalkit.answer_ok(qmatch, r["answer"]) if qmatch else None
            except Exception as ex:
                r = {"answer": f"Erreur : {ex}", "seconds": 0, "tokens": 0, "steps": 0, "tool_calls": 0, "sources": [], "ok": None}
            r.update(type="result", system=system)
            yield f"data: {json.dumps(r, ensure_ascii=False)}\n\n"
        yield 'data: {"type":"done"}\n\n'
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/api/article/{aid}")
def article(aid: str):
    a = rag.get_index().articles.get(aid)
    if not a:
        raise HTTPException(404)
    return a


@app.get("/api/results")
def results():
    out = {}
    for name in ("eval_retrieval", "eval_systems"):
        f = ROOT / "results" / f"{name}.json"
        out[name] = json.load(open(f, encoding="utf-8")) if f.exists() else None
    return out
