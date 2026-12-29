"""Boucle d'agent de type ReAct. Le modèle choisit à chaque étape une action, sous forme de JSON contraint par un
schéma (décodage guidé d'Ollama) : c'est ce qui rend la boucle fiable avec de petits modèles locaux, dont l'appel
d'outils natif est peu fiable. Le choix de l'action, des arguments et de l'arrêt reste entièrement celui du modèle."""
from __future__ import annotations

import json
import re
import time

from . import llm
from .tools import run_tool

TOOL_DOC = {
    "rechercher_documents": "rechercher_documents : cherche dans le texte officiel du RGPD et de l'AI Act. "
                            "action_input = une requête courte en français sur UNE notion (mots-clés du texte juridique : sanction, amende, interdit…). "
                            "Préfixe « RGPD: » ou « AI Act: » pour limiter la recherche à un seul texte.",
    "lire_article": "lire_article : lit un article en entier. action_input = « RGPD 83 » ou « AI Act 99 ».",
    "calculatrice": "calculatrice : calcule une expression, par exemple 0.04*600000000 ou max(20000000, 24000000). "
                    "action_input = l'expression (chiffres, + - * / max min, pas de texte).",
}
EXAMPLE = (
    '{"thought": "Je dois d\'abord trouver le seuil dans les textes.", "action": "rechercher_documents", '
    '"action_input": "délai de notification d\'une violation de données"}\n'
    'Observation : [RGPD-art33#1] RGPD — Article 33 … dans les meilleurs délais et, si possible, 72 heures au plus tard …\n'
    '{"thought": "J\'ai le chiffre, je peux conclure.", "action": "reponse_finale", '
    '"action_input": "72 heures au plus tard (RGPD, article 33)."}'
)


def system_prompt(tools: list[str]) -> str:
    docs = "\n".join("- " + TOOL_DOC[t] for t in tools)
    has_docs = "rechercher_documents" in tools
    return (
        "Tu es un agent qui répond en français. À chaque tour, tu réponds par UN SEUL objet JSON : "
        '{"thought": ..., "action": ..., "action_input": ...}.\n'
        f"Actions possibles :\n{docs}\n- reponse_finale : action_input = la réponse finale, brève, qui reprend TOUS les montants demandés et la comparaison.\n"
        "Le champ thought tient en UNE phrase courte.\n"
        "Règles : ne fais JAMAIS un calcul de tête : tout pourcentage ou comparaison de montants passe par calculatrice ; une action par tour ; "
        + ("cherche chaque fait nécessaire dans les textes (une recherche par fait) avant de calculer, et cite l'article utilisé ; "
           "n'invente aucun chiffre qui ne figure pas dans une observation. "
           "Astuce de vocabulaire : les sanctions s'appellent « amendes administratives » et les seuils s'écrivent "
           "« jusqu'à X EUR ou Y % du chiffre d'affaires annuel mondial, le montant le plus élevé étant retenu ». "
           if has_docs else
           "tu n'as accès à aucun document : donne les seuils que tu connais, puis calcule. ")
        + "Quand tu as le résultat du calcul, donne reponse_finale sans refaire d'appel.\n\nExemple de format :\n" + EXAMPLE
    )


def schema(tools: list[str]) -> dict:
    return {"type": "object",
            "properties": {"thought": {"type": "string", "maxLength": 220},
                           "action": {"type": "string", "enum": [*tools, "reponse_finale"]},
                           "action_input": {"type": "string", "maxLength": 500}},
            "required": ["thought", "action", "action_input"]}


def _args(name: str, s: str) -> dict:
    if name == "calculatrice":
        return {"expression": s}
    if name == "lire_article":
        m = re.search(r"(rgpd|ai\s*act)\D*(\d+)", s, re.I)
        return {"doc": m.group(1) if m else "RGPD", "article": int(m.group(2)) if m else 0}
    return {"query": s}


def run_agent(question: str, tools: list[str], model: str | None = None, max_steps: int = 6,
              temperature: float = 0.0):
    """Générateur d'événements : step / tool_call / observation / final (toujours en dernier)."""
    msgs = [{"role": "system", "content": system_prompt(tools)}, {"role": "user", "content": question}]
    fmt = schema(tools)
    pt = ct = n_calls = 0
    t0 = time.time()
    sources: dict[str, dict] = {}
    answer, step = "", 0
    seen_calls: set = set()
    for step in range(1, max_steps + 1):
        if step == max_steps and step > 1:  # budget : dernière étape, on force la conclusion
            msgs.append({"role": "user", "content": "Dernière étape : donne maintenant reponse_finale avec les informations obtenues."})
            fmt = schema([])
        r = llm.chat(msgs, model=model, temperature=temperature, fmt=fmt, max_tokens=260)
        pt += r["prompt_tokens"]
        ct += r["completion_tokens"]
        for retry_temp in (0.4, 0.7):  # sortie JSON dégénérée (boucle de répétition) : on retente avec du bruit
            try:
                json.loads(r["content"])
                break
            except Exception:
                r2 = llm.chat(msgs, model=model, temperature=retry_temp, fmt=fmt, max_tokens=260)
                r["prompt_tokens"] += r2["prompt_tokens"]; r["completion_tokens"] += r2["completion_tokens"]
                r["seconds"] = round(r["seconds"] + r2["seconds"], 2); r["content"] = r2["content"]
        try:
            j = json.loads(r["content"])
            thought, action = str(j.get("thought", "")), j["action"]
            inp = re.sub(r"[\s'\"}]+$", "", str(j.get("action_input", "")))  # le modèle ajoute parfois « '} » en fin de chaîne
        except Exception:
            yield {"type": "step", "step": step, "thought": "(sortie illisible)", "seconds": r["seconds"],
                   "prompt_tokens": r["prompt_tokens"]}
            msgs += [{"role": "assistant", "content": r["content"]},
                     {"role": "user", "content": "Réponds par un objet JSON valide."}]
            continue
        yield {"type": "step", "step": step, "thought": thought, "seconds": r["seconds"],
               "prompt_tokens": r["prompt_tokens"]}
        msgs.append({"role": "assistant", "content": r["content"]})
        if action == "reponse_finale":
            answer = inp
            break
        n_calls += 1
        args = _args(action, inp)
        key = (action, inp.strip().lower())
        if key in seen_calls:  # garde-fou : le même appel deux fois ne sert à rien
            yield {"type": "tool_call", "step": step, "name": action, "args": args}
            obs = "Appel déjà effectué avec le même argument : utilise son résultat ou donne reponse_finale."
            yield {"type": "observation", "step": step, "name": action, "text": obs, "n_hits": 0}
            msgs.append({"role": "user", "content": "Observation : " + obs})
            continue
        seen_calls.add(key)
        yield {"type": "tool_call", "step": step, "name": action, "args": args}
        obs, hits = run_tool(action, args)
        for h in hits:
            sources[h["id"]] = {"id": h["id"], "title": h["title"], "text": h["text"][:300]}
        yield {"type": "observation", "step": step, "name": action, "text": obs[:1500], "n_hits": len(hits)}
        msgs.append({"role": "user", "content": "Observation : " + obs})
    else:
        answer = "(arrêt : nombre maximal d'étapes atteint sans réponse finale)"
    yield {"type": "final", "answer": answer, "steps": step, "tool_calls": n_calls,
           "prompt_tokens": pt, "completion_tokens": ct, "seconds": round(time.time() - t0, 2),
           "sources": list(sources.values()), "model": model or llm.DEFAULT_MODEL}
