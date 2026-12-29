"""Outils de l'agent : calculatrice sûre (ast, jamais eval), recherche RAG, lecture d'article."""
from __future__ import annotations

import ast
import re
import operator as op

from .rag import get_index

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow,
        ast.USub: op.neg, ast.UAdd: op.pos, ast.Mod: op.mod}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
        if isinstance(n.op, ast.Pow) and abs(_ev(n.right)) > 10:
            raise ValueError("exposant trop grand")
        return _OPS[type(n.op)](_ev(n.left), _ev(n.right))
    if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
        return _OPS[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("max", "min") and n.args:
        f = max if n.func.id == "max" else min
        return f(_ev(a) for a in n.args)
    raise ValueError("expression non autorisée")


def calculatrice(expression: str) -> str:
    e = expression.replace(" ", "").replace(",", ".").replace("%", "/100").replace("×", "*").replace("^", "**")
    e = e.replace("€", "").replace("EUR", "")
    try:
        v = _ev(ast.parse(e, mode="eval"))
    except Exception as ex:
        return f"Erreur de calcul : {ex}. Utilise des nombres, + - * / et max(a, b)."
    return f"{v:,.2f}".replace(",", " ").rstrip("0").rstrip(".") if isinstance(v, float) else f"{v:,}".replace(",", " ")


def rechercher_documents(query: str, k: int = 4, mode: str = "hybride") -> tuple[str, list[dict]]:
    doc = None
    m = re.match(r"\s*(rgpd|ai\s*act)\s*:\s*(.*)", query, re.I | re.S)
    if m:
        doc, query = ("RGPD" if m.group(1).lower() == "rgpd" else "AI Act"), m.group(2)
    # pool élargi puis un seul passage par article : évite 4 résultats du même article
    hits = get_index().search(query, mode=mode, k=int(k), pool=40, doc=doc, distinct_articles=True)
    txt = "\n\n".join(f"[{h['id']}] {h['title']}\n{h['text'][:900]}" for h in hits)
    return txt or "Aucun résultat.", hits


def lire_article(doc: str, article: int) -> str:
    d = "AI Act" if "ai" in doc.lower() else "RGPD"
    a = get_index().article_text(d, int(article))
    return f"{d} — Article {a['article']} ({a['title']})\n{a['text'][:3500]}" if a else "Article introuvable."


def date_du_jour() -> str:
    import datetime
    return datetime.date.today().isoformat()


SCHEMAS = {
    "calculatrice": {"type": "function", "function": {
        "name": "calculatrice",
        "description": "Évalue une expression arithmétique (+ - * / max(a,b) min(a,b)). Exemple : max(20000000, 0.04*500000000)",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    "rechercher_documents": {"type": "function", "function": {
        "name": "rechercher_documents",
        "description": "Recherche dans le texte officiel du RGPD et de l'AI Act. Renvoie les passages les plus pertinents avec leur identifiant.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "requête de recherche en français"}},
                       "required": ["query"]}}},
    "lire_article": {"type": "function", "function": {
        "name": "lire_article",
        "description": "Lit le texte complet d'un article. doc = 'RGPD' ou 'AI Act'.",
        "parameters": {"type": "object", "properties": {"doc": {"type": "string"}, "article": {"type": "integer"}},
                       "required": ["doc", "article"]}}},
}


def run_tool(name: str, args: dict):
    """Renvoie (observation texte, hits éventuels)."""
    try:
        if name == "calculatrice":
            return calculatrice(str(args.get("expression", ""))), []
        if name == "rechercher_documents":
            return rechercher_documents(str(args.get("query", "")), int(args.get("k", 4)))
        if name == "lire_article":
            return lire_article(str(args.get("doc", "")), int(args.get("article", 0))), []
    except Exception as ex:  # l'erreur est renvoyée au modèle, qui peut se corriger
        return f"Erreur d'outil : {ex}", []
    return f"Outil inconnu : {name}", []
