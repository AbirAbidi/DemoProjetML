@echo off
rem Lance le laboratoire : http://127.0.0.1:8000
cd /d "%~dp0"
if not exist data\corpus.jsonl python download_corpus.py
start "" http://127.0.0.1:8000
python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
