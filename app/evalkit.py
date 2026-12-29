"""Évaluation à base de règles (pas de LLM-juge : un modèle de 3-4 Md de paramètres serait un juge peu fiable)."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .rag import norm

DATA = Path(__file__).resolve().parent.parent / "data"
ABSTAIN = re.compile(
    r"ne trouve pas|pas mentionn|aucune (mention|information|disposition|indication)|ne (traite|contient|prévoit|parle) pas|"
    r"n'est pas (mentionn|abord|prévu|traité)|pas d'information|ne permet pas|ne précise pas|n'apparaît pas|"
    r"ne (m'|me )?permettent pas|pas (de )?(réponse|mention)|aucun (article|passage|document)", re.I)


def questions() -> list[dict]:
    return json.load(open(DATA / "eval_questions.json", encoding="utf-8"))


def _flat(s: str) -> str:
    s = norm(s).replace(" ", "").replace("\u202f", "").replace("\xa0", "")
    s = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", s)  # séparateurs de milliers : 1.000.000 -> 1000000
    return s


def answer_ok(q: dict, answer: str) -> bool:
    if q["expect"] == ["ABSTAIN"]:
        return bool(ABSTAIN.search(answer))
    a = _flat(answer)
    return all(re.search(p, a) for p in q["expect"])


def retrieval_metrics(ranked_article_ids: list[str], gold: list[str], k: int) -> dict:
    """ranked_article_ids : article de chaque chunk retourné, dans l'ordre (doublons autorisés)."""
    top = ranked_article_ids[:k]
    found = [g for g in gold if g in top]
    first = next((i for i, a in enumerate(ranked_article_ids, 1) if a in gold), None)
    return {"recall": len(found) / len(gold), "rr": 1 / first if first else 0.0,
            "hit": 1.0 if found else 0.0}
