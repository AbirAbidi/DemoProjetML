"""Évaluation reproductible : (1) récupération sans LLM, (2) 4 systèmes de bout en bout.
Usage : python eval_run.py retrieval | systems [--model M] [--runs N] [--temp T] [--only ID,ID] | all
Sorties : results/eval_retrieval.json, results/eval_systems.json
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

from app import agent as ag, evalkit, llm, rag

RES = Path(__file__).parent / "results"
RES.mkdir(exist_ok=True)
KS = (1, 3, 5)


def eval_retrieval():
    """Récupération sans LLM, pour 3 modes de recherche et 4 tailles de passages (ablation du découpage)."""
    qs = [q for q in evalkit.questions() if q["gold"]]
    out = {"n_questions": len(qs), "ks": KS, "default_chunk": rag.MAX_CHARS, "by_chunk": {}}
    for size in (350, 700, 1400, 2800):
        ix = rag.Index(size)
        res = {"n_chunks": len(ix.chunks), "modes": {}, "per_question": {}}
        for mode in ("bm25", "dense", "hybride"):
            agg = {k: [] for k in KS}
            rr = []
            for q in qs:
                hits = ix.search(q["question"], mode, 10)
                ranked = [h["article_id"] for h in hits]
                res["per_question"].setdefault(q["id"], {})[mode] = ranked[:5]
                for k in KS:
                    agg[k].append(evalkit.retrieval_metrics(ranked, q["gold"], k)["recall"])
                rr.append(evalkit.retrieval_metrics(ranked, q["gold"], 10)["rr"])
            res["modes"][mode] = {"mrr": round(st.mean(rr), 3), **{f"recall@{k}": round(st.mean(agg[k]), 3) for k in KS}}
        out["by_chunk"][str(size)] = res
        print(size, res["n_chunks"], json.dumps(res["modes"]), flush=True)
    out["modes"] = out["by_chunk"][str(rag.MAX_CHARS)]["modes"]
    json.dump(out, open(RES / "eval_retrieval.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def run_system(system: str, question: str, model: str, temp: float):
    if system == "llm":
        r = llm.chat([{"role": "system", "content": "Réponds en français, de façon concise et précise."},
                      {"role": "user", "content": question}], model=model, temperature=temp)
        return {"answer": r["content"], "seconds": r["seconds"], "tokens": r["prompt_tokens"] + r["completion_tokens"],
                "steps": 1, "tool_calls": 0, "sources": []}
    if system == "rag":
        t0 = time.time()
        hits = rag.get_index().search(question, "hybride", 5)
        r = llm.chat(rag.build_prompt(question, hits), model=model, temperature=temp)
        return {"answer": r["content"], "seconds": round(time.time() - t0, 2),
                "tokens": r["prompt_tokens"] + r["completion_tokens"], "steps": 1, "tool_calls": 0,
                "sources": [h["article_id"] for h in hits]}
    tools = ["calculatrice"] if system == "agent" else ["rechercher_documents", "lire_article", "calculatrice"]
    f = list(ag.run_agent(question, tools, model=model, temperature=temp))[-1]
    return {"answer": f["answer"], "seconds": f["seconds"], "tokens": f["prompt_tokens"] + f["completion_tokens"],
            "steps": f["steps"], "tool_calls": f["tool_calls"], "sources": [s["id"] for s in f["sources"]]}


CORE = {"F1", "F2", "C1", "M1", "M2", "M5", "H1", "H2"}


def eval_systems(model, runs, temp, only, systems=("llm", "rag", "agent", "agent_rag"), fname="eval_systems.json"):
    # par défaut : 5 questions « noyau » (quelques minutes) ; --full pour les 19
    qs = [q for q in evalkit.questions() if q["id"] in (only or CORE)]
    f = RES / fname
    out = json.load(open(f, encoding="utf-8")) if f.exists() else {"records": []}
    out["model"], out["temperature"] = model, temp
    done = {(r["qid"], r["system"], r["run"]) for r in out["records"]}
    for q in qs:
        for system in systems:
            for run in range(runs):
                if (q["id"], system, run) in done:
                    continue
                try:
                    r = run_system(system, q["question"], model, temp)
                except Exception as ex:  # on enregistre l'échec au lieu de l'ignorer
                    r = {"answer": f"ERREUR: {ex}", "seconds": 0, "tokens": 0, "steps": 0, "tool_calls": 0, "sources": []}
                r.update(qid=q["id"], category=q["category"], system=system, run=run,
                         ok=evalkit.answer_ok(q, r["answer"]))
                out["records"].append(r)
                print(f"{q['id']} {system:9s} run{run} ok={r['ok']} {r['seconds']}s steps={r['steps']}", flush=True)
                json.dump(out, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["retrieval", "systems", "all"])
    p.add_argument("--model", default=llm.DEFAULT_MODEL)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--temp", type=float, default=0.0)
    p.add_argument("--only", default="")
    p.add_argument("--full", action="store_true", help="toutes les questions (long)")
    p.add_argument("--systems", default="llm,rag,agent,agent_rag")
    p.add_argument("--out", default="eval_systems.json")
    a = p.parse_args()
    if a.what in ("retrieval", "all"):
        eval_retrieval()
    if a.what in ("systems", "all"):
        eval_systems(a.model, a.runs, a.temp, (set(q["id"] for q in evalkit.questions()) if a.full else set(filter(None, a.only.split(",")))), tuple(a.systems.split(",")), a.out)
