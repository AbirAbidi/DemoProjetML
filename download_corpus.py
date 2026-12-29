"""Télécharge le RGPD et l'AI Act (texte officiel FR, Office des publications de l'UE)
et les découpe par article dans data/corpus.jsonl.

Usage : python download_corpus.py
"""
import json
import re
import sys
from pathlib import Path

import requests
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import warnings

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

HERE = Path(__file__).parent
RAW = HERE / "corpus_raw"
OUT = HERE / "data" / "corpus.jsonl"

DOCS = {
    "RGPD": ("32016R0679", "Règlement (UE) 2016/679 (RGPD)"),
    "AI Act": ("32024R1689", "Règlement (UE) 2024/1689 (AI Act)"),
}
URL = "https://publications.europa.eu/resource/celex/{celex}"


def fetch(celex: str) -> str:
    RAW.mkdir(exist_ok=True)
    f = RAW / f"{celex}.xhtml"
    if not f.exists() or f.stat().st_size < 100_000:
        r = requests.get(
            URL.format(celex=celex),
            headers={"Accept": "application/xhtml+xml", "Accept-Language": "fr"},
            timeout=180,
        )
        r.raise_for_status()
        f.write_bytes(r.content)
    return f.read_text(encoding="utf-8")


def clean(t: str) -> str:
    t = t.replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()


def para_text(div) -> str:
    """Texte d'un bloc : on recolle les marqueurs de liste ('a)', '1.') à leur ligne."""
    lines = []
    for p in div.find_all("p"):
        s = clean(p.get_text(" ", strip=True))
        if s:
            lines.append(s)
    out, i = [], 0
    while i < len(lines):
        if re.fullmatch(r"(\(?\w{1,3}[\).])", lines[i]) and i + 1 < len(lines):
            out.append(lines[i] + " " + lines[i + 1])
            i += 2
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def parse(doc: str, celex: str, label: str):
    soup = BeautifulSoup(fetch(celex), "lxml")
    rows = []
    for div in soup.find_all("div", id=re.compile(r"^art_\d+$")):
        num = div["id"].split("_")[1]
        ti = div.find("p", class_="oj-sti-art")
        title = clean(ti.get_text(" ", strip=True)) if ti else ""
        body = div.find_all("div", recursive=False) or [div]
        text = para_text(div)
        # retire les deux premières lignes (« Article N » + intitulé) déjà dans les métadonnées
        text = "\n".join(l for l in text.split("\n") if not re.fullmatch(r"Article.{1,12}", l) and l != title)
        if len(text) < 40:
            continue
        rows.append(
            {"id": f"{doc}-art{num}", "doc": doc, "doc_label": label, "article": int(num),
             "title": title, "text": text}
        )
    # annexe III de l'AI Act (liste des systèmes à haut risque)
    for div in soup.find_all("div", id=re.compile(r"^anx_(III|IV|I)$")):
        num = div["id"].split("_")[1]
        text = para_text(div)
        if len(text) > 200:
            rows.append(
                {"id": f"{doc}-annexe{num}", "doc": doc, "doc_label": label, "article": 1000 + len(num),
                 "title": f"Annexe {num}", "text": text}
            )
    return rows


def main():
    OUT.parent.mkdir(exist_ok=True)
    allrows = []
    for doc, (celex, label) in DOCS.items():
        rows = parse(doc, celex, label)
        print(f"{doc}: {len(rows)} articles/annexes")
        allrows += rows
    with OUT.open("w", encoding="utf-8") as f:
        for r in allrows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("->", OUT, f"({sum(len(r['text']) for r in allrows)//1000} k caractères)")


if __name__ == "__main__":
    sys.exit(main())
