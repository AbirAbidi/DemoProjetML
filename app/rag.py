"""Moteur RAG : découpage, BM25, embeddings denses (multilingual-e5), fusion RRF, prompt."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus.jsonl"
EMB_MODEL = "intfloat/multilingual-e5-small"
import os
MAX_CHARS = int(os.environ.get("DEMO_CHUNK", "700"))  # taille cible d'un chunk en caractères (≈ 175 tokens)

STOP = set(
    "le la les un une des du de d l et ou en au aux a à est sont que qui quoi dont ce cet cette ces se sa son ses "
    "leur leurs pour par sur dans avec sans sous ne pas plus ainsi y il elle ils elles on nous vous leurs si ni "
    "comme entre vers tout tous toute toutes etre avoir fait faire peut peuvent doit doivent article paragraphe "
    "quel quelle quels quelles quelle combien".split()
)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", norm(text))
    out = []
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        if len(t) > 4 and t.endswith(("s", "x")):  # racinisation minimale du pluriel
            t = t[:-1]
        out.append(t)
    return out


def load_articles() -> list[dict]:
    return [json.loads(l) for l in CORPUS.open(encoding="utf-8")]


def chunk_article(a: dict, max_chars: int = MAX_CHARS) -> list[dict]:
    """Découpage structurel : un article = 1 chunk, sinon coupe par alinéas (≤ max_chars)."""
    head = f"{a['doc']} — {a['title'] if a['article'] >= 1000 else 'Article ' + str(a['article'])}"
    if a["article"] < 1000 and a["title"]:
        head += f" ({a['title']})"
    parts, cur = [], ""
    for line in a["text"].split("\n"):
        if cur and len(cur) + len(line) > max_chars:
            parts.append(cur)
            cur = ""
        cur += line + "\n"
        while len(cur) > max_chars * 1.6:  # alinéa géant : coupe sur les phrases
            cut = cur.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > 200 else max_chars
            parts.append(cur[:cut])
            cur = cur[cut:].lstrip()
    if cur.strip():
        parts.append(cur)
    return [
        {
            "id": f"{a['id']}#{i + 1}",
            "article_id": a["id"],
            "doc": a["doc"],
            "article": a["article"],
            "title": head,
            "text": p.strip(),
            "part": f"{i + 1}/{len(parts)}",
        }
        for i, p in enumerate(parts)
    ]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean()
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, q: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(q):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t)
                if f:
                    s[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


class Index:
    def __init__(self, max_chars: int | None = None):
        self.max_chars = max_chars or MAX_CHARS
        self.cache = ROOT / "data" / f"embeddings_{self.max_chars}.npz"
        self.articles = {a["id"]: a for a in load_articles()}
        self.chunks = [c for a in self.articles.values() for c in chunk_article(a, self.max_chars)]
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25([tokenize(c["title"] + " " + c["text"]) for c in self.chunks])
        self._model = None
        self.emb = self._load_embeddings()

    # --- embeddings -------------------------------------------------------
    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMB_MODEL)
        return self._model

    def _load_embeddings(self) -> np.ndarray:
        sig = f"{len(self.chunks)}:{sum(len(c['text']) for c in self.chunks)}:{self.max_chars}"
        if self.cache.exists():
            z = np.load(self.cache, allow_pickle=False)
            if str(z["sig"]) == sig:
                return z["emb"]
        passages = ["passage: " + c["title"] + "\n" + c["text"] for c in self.chunks]
        emb = self.model.encode(passages, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        np.savez(self.cache, emb=emb.astype("float32"), sig=sig)
        return emb.astype("float32")

    def embed_query(self, q: str) -> np.ndarray:
        return self.model.encode(["query: " + q], normalize_embeddings=True)[0]

    # --- recherche --------------------------------------------------------
    def search(self, query: str, mode: str = "hybride", k: int = 5, pool: int = 30, doc: str | None = None,
               distinct_articles: bool = False) -> list[dict]:
        """mode ∈ {bm25, dense, hybride}. Renvoie les k meilleurs chunks avec les scores/rangs de chaque méthode."""
        n = len(self.chunks)
        bm = self.bm25.scores(tokenize(query))
        de = self.emb @ self.embed_query(query) if mode != "bm25" else np.zeros(n)
        bm_rank = {i: r for r, i in enumerate(np.argsort(-bm)[:pool], 1)} if bm.max() > 0 else {}
        de_rank = {i: r for r, i in enumerate(np.argsort(-de)[:pool], 1)}
        if mode == "bm25":
            order = [i for i in np.argsort(-bm)[:k] if bm[i] > 0]
            fused = {i: float(bm[i]) for i in order}
        elif mode == "dense":
            order = list(np.argsort(-de)[:k])
            fused = {i: float(de[i]) for i in order}
        else:  # Reciprocal Rank Fusion, k=60
            fused = {}
            for ranks in (bm_rank, de_rank):
                for i, r in ranks.items():
                    fused[i] = fused.get(i, 0.0) + 1.0 / (60 + r)
            order = sorted(fused, key=fused.get, reverse=True)[:k]
        if doc or distinct_articles:  # filtre par texte et/ou un seul passage par article
            allowed = [i for i in sorted(fused, key=fused.get, reverse=True) if not doc or self.chunks[i]["doc"] == doc]
            if doc and len(allowed) < k:  # complète depuis tout le corpus filtré
                extra = np.argsort(-(self.emb @ self.embed_query(query)))
                allowed += [int(i) for i in extra if self.chunks[int(i)]["doc"] == doc and int(i) not in allowed][: k * 3]
                for i in allowed:
                    fused.setdefault(i, float(de[i]) if mode != "bm25" else float(bm[i]))
            seen, order = set(), []
            for i in allowed:
                a = self.chunks[i]["article_id"]
                if distinct_articles and a in seen:
                    continue
                seen.add(a)
                order.append(i)
            order = order[:k]
        return [
            {
                **self.chunks[i],
                "score": round(fused[i], 4),
                "bm25": round(float(bm[i]), 2),
                "bm25_rank": bm_rank.get(i),
                "dense": round(float(de[i]), 3),
                "dense_rank": de_rank.get(i),
            }
            for i in order
        ]

    def article_text(self, doc: str, article: int) -> dict | None:
        return self.articles.get(f"{doc}-art{article}")


SYSTEM_RAG = (
    "Tu es un assistant juridique. Réponds en français, uniquement à partir du CONTEXTE fourni. "
    "Cite les sources entre crochets, par exemple [1], [2]. Si le contexte ne permet pas de répondre, "
    "dis-le clairement (« Je ne trouve pas la réponse dans les documents ») sans inventer. Sois concis."
)


def build_prompt(question: str, hits: list[dict]) -> list[dict]:
    ctx = "\n\n".join(f"[{i}] {h['title']}\n{h['text']}" for i, h in enumerate(hits, 1))
    return [
        {"role": "system", "content": SYSTEM_RAG},
        {"role": "user", "content": f"CONTEXTE :\n{ctx}\n\nQUESTION : {question}"},
    ]


_INDEX: Index | None = None


def get_index() -> Index:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX
