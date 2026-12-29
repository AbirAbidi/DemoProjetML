# Laboratoire RAG × Agentic AI

Assistant sur le **RGPD** et l'**AI Act** (texte officiel français, EUR-Lex) en quatre versions :
LLM seul, RAG, agent, agent + RAG (Agentic RAG). Tout tourne en local.

## Lancer
1. Installer [Ollama](https://ollama.com) puis un modèle : `ollama pull qwen3:4b-instruct-2507-q4_K_M`
   (un modèle plus petit, `qwen2.5:1.5b`, fonctionne pour le RAG mais pas pour l'agent).
2. `pip install -r requirements.txt`
3. Double-clic sur `run.bat` (ou `python download_corpus.py` puis `python -m uvicorn app.server:app --port 8000`),
   puis ouvrir http://127.0.0.1:8000. La première requête charge le modèle d'embedding (~30 s).

Modèle par défaut : variable d'environnement `DEMO_MODEL`. Taille des passages : `DEMO_CHUNK` (700 caractères par défaut).

## Évaluation reproductible
```
python eval_run.py retrieval          # récupération (sans LLM) + ablation de la taille des passages
python eval_run.py systems      # 4 systèmes × 8 questions « noyau » (~20 min sur CPU sans GPU)
python eval_run.py systems --full   # les 19 questions (long)
python eval_run.py systems --runs 3 --temp 0.5 --only M1,M2,M5 --systems rag,agent_rag --out eval_reliability.json
```
Les résultats sont écrits dans `results/*.json` et affichés dans l'onglet *Évaluation*.

## Structure
`app/rag.py` index (BM25, e5, RRF) · `app/agent.py` boucle ReAct · `app/tools.py` outils (calculatrice sûre, recherche, lecture) ·
`app/evalkit.py` vérifications à base de règles · `app/server.py` API + SSE · `app/static/index.html` interface.
