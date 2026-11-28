# Voice Data Analyst

Ask your data a question **out loud**. The app transcribes it locally, writes and checks the SQL, runs it read-only, shows a chart, a table and the SQL, and **explains the answer aloud** with a local voice. You never type SQL.

> **CS 4063 – Natural Language Processing, Fall 2026 – Course Project: Project 4 (Voice Data Analyst)**

| Member | Registration no. |
|---|---|
| Amna Malik | 22i-2715 |
| Fizza Ali | 22i-8787 |

## What runs where

| Part | Where it runs | Technology |
|---|---|---|
| Speech recognition (ASR) | **Local** (CPU) | faster-whisper `base.en` (`tiny.en` on slow CPUs via `ASR_MODEL`), int8, biased with words from your database |
| Speech synthesis (TTS) | **Local** (CPU) | Kokoro-82M int8 (ONNX) |
| Voice activity detection, mic capture | Local (browser) | AudioWorklet + energy VAD |
| Domain-word correction, schema profiling, routing, SQL safety, self-repair, charts | **Local** | Python: rapidfuzz, jellyfish (Metaphone), sqlglot, SQLAlchemy, DuckDB |
| Question → SQL, insight sentence | **LLM API** (your key) | default `claude-haiku-4-5`; **used for the reported evaluation: Groq `openai/gpt-oss-120b`** (OpenAI-compatible); also OpenAI, Gemini or local Ollama |
| Databases | Local files or your own servers | SQLite, PostgreSQL, MySQL, CSV/Parquet/JSON (via DuckDB) |

Only the *text* of the question, a compact slice of the schema and (for the optional insight sentence) at most 15 result rows are sent to the LLM. Audio never leaves your laptop. Set `EXPLAIN_WITH_LLM=0` to stop result rows from being sent.

## Architecture

![architecture](docs/architecture.png)

One spoken question, step by step:

![sequence](docs/sequence.png)

One spoken turn: **mic → local Whisper → question guard → domain-word correction (against real DB values) → follow-up / clarification state → source routing + schema selection → LLM writes SQL → SQL guard (AST) → read-only execution → self-repair on error → chart + table + SQL → headline spoken first, insight sentence second (local Kokoro)**. Every stage is timed. Full description: [docs/REPORT.md](docs/REPORT.md).

## Setup (Windows / macOS / Linux)

Use Python **3.12** (3.10–3.12 work; 3.14 lacks wheels for the audio packages). On Windows: `py -3.12 -m venv .venv`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows      (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python scripts/download_models.py # one time, ~330 MB: Whisper base.en + Kokoro voice
copy .env.example .env            # then put your LLM key in .env   (macOS/Linux: cp)
python scripts/make_demo_data.py  # creates a small Olist-style demo database (skip if you have the real Olist data)
run.bat                           # macOS/Linux: ./run.sh      -> open http://127.0.0.1:8000
```

### Using the real Olist dataset
1. Download the Kaggle *Brazilian E-Commerce Public Dataset by Olist* CSVs into `data/olist_raw/`.
2. `python scripts/load_olist.py data/olist_raw data/olist.sqlite` – the app picks up `data/olist.sqlite` automatically.

### LLM options (`.env`)
```
LLM_PROVIDER=anthropic   LLM_API_KEY=sk-ant-...            # default
LLM_PROVIDER=openai      LLM_API_KEY=...  LLM_BASE_URL=https://api.groq.com/openai/v1  LLM_MODEL=llama-3.3-70b-versatile
LLM_PROVIDER=ollama      LLM_MODEL=qwen2.5:3b              # fully local; noticeably weaker SQL
```

## Using it

* Click the microphone (or hold **Space**), ask, and stop talking – it ends the question by itself. Or type in the box.
* **Connect another database** in the left panel: paste a connection string (`postgresql://user:pass@host/db`, `mysql://…`) or a file path (`.sqlite`, `.duckdb`, `.csv`, `.parquet`, `.json`), or drop files on the box. No setup: tables, keys, values and dates are discovered automatically, and the new data is usable seconds later.
* Several sources can be connected at once. The question is routed to the right one; if it could be either, the assistant asks aloud *which*.
* Vague questions get a spoken question back ("Best by which measure? total revenue, number of orders, or average review score?"); answer by voice.
* Follow-ups edit the previous query: *"now break it down by month"*, *"same for 2017"*, *"only for Sao Paulo"*.
* Dangerous requests (delete/update, passwords, file access, dumps, prompt injection) are refused aloud and nothing is run.
* *Latency & metrics* tab: time per stage, from the end of the question to the first spoken audio.

## Tests and evaluation

```bash
python -m pytest tests -q                  # 79 tests, no network / models needed (scripted fake LLM, ASR, TTS)
PG_TEST_URL=postgresql://user@host:5432/olist_pg python -m pytest tests -q   # adds the SQLite+PostgreSQL+CSV test

python -m eval.attacks_run                 # safety: dev + held-out spoken attacks, dangerous SQL in 4 dialects, DB unchanged
python -m eval.sql_accuracy                # execution accuracy of the real LLM on 32 gold questions (needs your API key)
python -m eval.domain_words                # domain-word accuracy before/after correction (simulated mishearings)
python -m eval.domain_words --audio        # same with the REAL pipeline: Kokoro speaks, Whisper listens
python -m eval.latency --audio             # per-stage latency over the real voice path
python -m eval.run_all --audio             # everything -> eval/results/SUMMARY.md
```
Results of our own runs are in `docs/REPORT.md` (section 6) and `eval/results/`.

## Repository map

```
analyst/   config, llm, sources (connect/read-only/timeouts), profiler, correction, guard, schema_select, nl2sql,
           repair, clarify, present, pipeline (orchestrator + timings), session, asr, tts, server (FastAPI + WebSocket)
frontend/  index.html (UI, mic + VAD, charts), vendor/chart.umd.js (bundled, works offline)
scripts/   download_models.py, make_demo_data.py, load_olist.py, copy_to_db.py
tests/     pytest suite + fakes      eval/   evaluation harness, gold questions, attack sets
docs/      REPORT.md/.docx, architecture.png, sequence.png, architecture.dot, DEMO_SCRIPT.md, VIVA_GUIDE.md
```

## Troubleshooting
* *"Speech recognition missing / loading"* – run `python scripts/download_models.py`; the first start loads the model (~10 s).
* *Voice pill says "browser fallback"* – the Kokoro files are not in `models/kokoro/`; the OS voice is used instead (also local, lower quality).
* *"LLM: no API key"* – set `LLM_API_KEY` in `.env` and restart.
* *Microphone blocked* – use `http://127.0.0.1:8000` (not a LAN IP), allow the mic, or type the question.
* *Slow first answer* – the first Whisper/Kokoro call warms up; use `ASR_MODEL=tiny.en` on slow laptops.
* *"Connection lost — retrying"* – the `websockets` package is missing: `pip install websockets`.
* *Kokoro `BadZipFile`* – a model file was truncated; delete `models/kokoro/` and rerun `python scripts/download_models.py`.
* *Voice answers start late on a slow CPU* – Kokoro runs near real time on laptops; the answer is spoken in short chunks so the first audio starts early.
