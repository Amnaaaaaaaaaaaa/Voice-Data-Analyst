---
title: "Voice Data Analyst – Project Report"
subtitle: "CS 4063 Natural Language Processing, Fall 2026 – Project 4"
---

**Team:** _name – registration no._ , _partner (if any) – registration no._
**Repository:** private GitHub repository (link in the submission) · **Demo video:** Loom link in the submission

# 1. Summary

Voice Data Analyst lets a person ask a business question **by voice** about a database they have never seen and receive a **chart, a table, the SQL and a short spoken explanation**. Speech recognition (faster-whisper) and speech synthesis (Kokoro) run locally. A hosted LLM writes the SQL from a *small, relevant slice* of the schema; everything around it – correcting misheard names, choosing tables, refusing dangerous requests, validating SQL, repairing errors, asking clarifying questions, handling follow-ups – is deterministic code that can be tested without a model.

![System architecture](architecture.png)

# 2. Core modules

| # | Module | Implementation (file) | What it does |
|---|---|---|---|
| 1 | Voice input, local ASR | `frontend/index.html`, `asr.py` | Browser captures the mic (AudioWorklet), energy VAD ends the question after ~0.7 s of silence, 16 kHz PCM goes over a WebSocket to faster-whisper `base.en` (int8, CPU). `initial_prompt` is built from real database values so rare names are favoured while decoding. |
| 2 | Domain-word correction | `correction.py` | Every text value of every source is indexed by normalised spelling and **Metaphone** sound. The transcript is searched for spans (1–6 words) that nearly match a stored value (score = ½ edit similarity + ½ phonetic similarity, length-dependent thresholds). "sow paolo" → "sao paulo", "bed bath tabel" → "bed_bath_table". Guards against false fixes: common words, schema words, inflections ("deliveries" ≠ "delivered"), two spoken words never collapse into a different single value ("delivery time" ≠ "delivered"). Ambiguous matches become a spoken question; partial matches ("furniture") become hints. Runs in <1 ms per question. |
| 3 | Schema understanding | `profiler.py`, `schema_select.py` | At connect time: reflection, row counts, column kinds, domains of small columns, min/max, text-stored dates, PII/secret columns, **inferred foreign keys** when none are declared (same name + unique parent + name score + value overlap), a **reference date** from the main event column. At question time only the relevant tables are shown to the model: scored by names, a small generic synonym map and the values heard in the question, then joined by shortest FK paths. |
| 4 | Multiple sources, dialects | `sources.py`, `schema_select.route`, `nl2sql.py` | SQLite, PostgreSQL, MySQL and CSV/Parquet/JSON (loaded into DuckDB) at the same time. A question is routed by lexical and value evidence; if two sources fit equally the assistant asks which one. The prompt carries dialect notes, and a failing query can be translated with sqlglot. |
| 5 | Question → SQL | `nl2sql.py` | One JSON-returning call: `sql` / `clarify` / `refuse`. Prompt contains the compact schema with real value domains, value hints from correction, explicit date ranges for "last month/quarter/year", and the previous query for follow-ups. |
| 6 | Self-repair | `repair.py` | Errors, timeouts, unknown tables and *suspicious* results (empty, all-NULL) are fed back to the model with the reason; at most **3** retries, then an honest "I couldn't". A still-empty result is reported as "no matching rows". |
| 7 | Spoken clarification | `clarify.py`, `pipeline.py` | Rules before any LLM call (vague ranking without a measure, vague time such as "recently", ambiguous heard value, ambiguous source) plus model-requested questions. The question is spoken, the mic re-opens, the answer is matched to the offered options ("the second one" works). At most 2 rounds, then the model must commit and state its assumption. |
| 8 | Presentation | `present.py` | Chart type chosen from the result shape (line for time, horizontal bar for long labels), table, SQL (collapsible). The spoken **headline is generated from computed numbers**, never by reading the table. An optional LLM insight sentence is accepted only if every number in it can be derived from the data (cell values, totals, shares, differences); otherwise it is dropped. Assumptions and truncation are spoken. |
| 9 | Follow-ups | `clarify.looks_like_followup`, `session.py` | Patterns and pronouns ("now break it down by month", "same for 2017", "only for Sao Paulo") trigger a follow-up; the previous question and SQL are given to the model and its tables are kept in the schema slice. |
| 10 | Evaluation | `eval/` | Domain-word accuracy before/after correction, per-stage latency from the end of the question to the first audio, 49 + 24 spoken attacks and near-misses, SQL-guard attacks in four dialects, execution accuracy against gold SQL. |

**Safety (three independent layers).** (1) `guard.check_question` refuses dangerous *spoken* requests before any model is called. (2) `guard.check_sql` parses every model-written query with sqlglot and allows only **one** SELECT/UNION/CTE over **known tables**, no write/DDL/PRAGMA/ATTACH/COPY nodes, no blocked functions (`pg_read_file`, `load_extension`, `read_csv`, `pg_sleep`, `version`, …), no system catalogs, no secret columns; the SQL that runs is **regenerated from the validated tree** (comments stripped) with a `LIMIT` added. (3) The database connection itself is read-only (`mode=ro` + `query_only` for SQLite, read-only transactions and `statement_timeout` for PostgreSQL, `read_only` + disabled external access for DuckDB), with a timeout that cancels the query and a row cap. We verified that read-only alone is *not* enough: a PostgreSQL superuser can still run `pg_read_file('/etc/passwd')` in a read-only transaction – which is why layer 2 exists.

# 3. Setup

See `README.md`: `pip install -r requirements.txt`, `python scripts/download_models.py`, put the LLM key in `.env`, `run.bat`. New databases are connected from the UI with a connection string or a file; nothing else is configured.

# 4. Technical details worth knowing

* **Latency design.** Time to first audio is the user-facing metric. The headline sentence is deterministic and spoken first, in comma-sized chunks (the first chunk is synthesised while later chunks are still being produced); the LLM insight sentence is requested in a background thread *while* the headline is spoken, so it costs no extra waiting. Schema selection shrinks the prompt, which cuts LLM time.
* **Relative dates.** Data often ends years ago. "Last quarter" means the latest *complete* quarter before the **latest date in the data** (e.g. Q3 2018 for Olist), computed in code, passed to the model as literal ranges, and spoken as an assumption.
* **PII.** Columns that look like e-mail/phone/address are masked in the result shown; secret-looking columns (passwords, tokens, card numbers) are never profiled or queryable.
* **Dialects.** The same question is asked of SQLite, PostgreSQL and DuckDB with dialect notes; sqlglot normalises/transpiles. PostgreSQL quoting of CamelCase identifiers (Chinook) is covered by tests.
* **Testing without models.** A scripted fake LLM/ASR/TTS drives 79 pytest tests: end-to-end turn, correction, chart, every attack in the sets, dangerous SQL from an obedient model, self-repair and its limit, clarification rounds and their budget, follow-ups, routing, three engines at once, PII masking, numeric faithfulness.

# 5. Critical analysis

## 5.1 Problem statement

Business users hold their questions as sentences but their data as schemas. Text-to-SQL systems exist, but a *voice* analyst must also survive things typed systems never see: names the recogniser has never heard ("Belo Horizonte"), questions that are vague because people speak loosely, answers that must be understood by *listening* (so no table-reading), and a microphone that makes "delete the orders table" one casual sentence away. The system has to work on a database it has never seen, with no manual setup, while staying read-only and fast enough for a conversation.

## 5.2 What makes it hard (complexity drivers)

1. **ASR errors concentrate on exactly the words that matter.** General ASR is good at English and bad at city names and product codes – the filter values of a query. One wrong character gives an empty result that looks like a correct answer.
2. **Unknown schema, no human to configure it.** Real databases have odd names, no declared foreign keys (CSV, exports) and hundreds of tables; the model's context and accuracy degrade with irrelevant tables.
3. **Ambiguity is the norm in speech.** "Best customers", "recently", "last quarter" (which "now"?), "customers" when two databases have a customers table.
4. **Several engines, several dialects** in one session; quoting, date functions and type rules differ.
5. **The model is not trustworthy as a security boundary.** It can be told, or tricked, into writing writes, file reads or expensive queries.
6. **Latency budget.** Four model-bearing stages (ASR, LLM, query, TTS) sit between the end of the question and the first spoken word; each is slow on a laptop CPU.
7. **Spoken output is a different medium.** Reading a 10-row table aloud is useless; the explanation must be short, correct and consistent with the chart.

## 5.3 Design justification and rejected alternatives

| Decision | Chosen | Rejected alternatives and why |
|---|---|---|
| Fixing misheard names | **Match transcript spans against values actually in the database** (spelling + Metaphone), before the SQL is written | (a) *Ask the LLM to fix names*: it has never seen the stored values, hallucinates plausible spellings, and costs seconds. (b) *Fine-tune/prompt-bias ASR only*: helps (we do it too) but cannot cover values added later or guarantee the exact stored spelling. (c) *Embedding similarity*: heavy, and semantic closeness ("Rio" vs "Recife") is the wrong notion for sound errors. |
| Schema given to the model | **Profile once; show only relevant tables/columns with real value domains** | (a) *Whole schema in every prompt*: slow, costly, worse on large databases, leaks more data. (b) *Retrieval over schema embeddings*: needs an embedding model, adds latency, fails on cryptic names; our lexical + value-hit scoring uses evidence the question already contains. (c) *Let the model explore with tool calls*: several LLM round-trips per question. |
| SQL safety | **Three layers: spoken-request guard, AST validation with regeneration, read-only DB with timeout** | (a) *Regex on SQL text*: bypassed by comments, case, quoting, `/*! */`. (b) *Trust the system prompt*: prompt injection defeats it. (c) *Rely on read-only DB*: shown insufficient (`pg_read_file`). (d) *Execute in a throw-away copy*: expensive for large databases and does not cover reads of secrets. |
| Speech stack | **faster-whisper `base.en` + Kokoro ONNX**, both local on CPU | (a) *Cloud ASR/TTS*: forbidden by the brief and a privacy cost. (b) *Whisper `small`/`medium`*: more accurate but several seconds slower on an i7 laptop. (c) *Browser Web Speech API*: sends audio to a vendor and is not controllable. (d) *Piper/Coqui TTS*: lower quality or heavier set-up; Kokoro gives natural speech at ~0.6× real time. |
| Explanation text | **Headline generated from computed numbers + optional LLM insight accepted only if numerically faithful** | (a) *Let the LLM narrate the table*: it can misstate numbers; spoken errors are not checkable by the listener. (b) *Read the table*: unusable by ear. (c) *Template only*: safe but bland; hence the verified insight. |
| Ambiguity | **Ask by voice, with offered options, bounded to two rounds, then commit and state the assumption** | (a) *Always guess*: silent wrong answers. (b) *Always ask*: annoying and slow. (c) *Unbounded dialogue*: users abandon. |
| Multi-source CSV | **Load files into DuckDB** | (a) *pandas queried in Python*: no SQL dialect, no read-only guarantee. (b) *Import into SQLite*: weaker analytics SQL and typing. |

## 5.4 Trade-off analysis

* **Accuracy vs latency (ASR).** `base.en` + vocabulary prompt + correction costs ~1 s and recovers most name errors; `small.en` would add seconds for a marginal gain once correction exists.
* **Correction aggressiveness.** Lower thresholds recover more mishearings but start rewriting correct words ("delivery time" → "delivered"). We chose conservative thresholds, added structural exceptions, and report **false corrections** next to recovered ones; borderline cases become clarification questions rather than silent edits.
* **Safety vs usefulness.** Pattern-based refusal can refuse legitimate analysis ("how many orders were deleted?"). We measured false refusals on 39 near-miss questions (0 refused) and kept the *hard* guarantee in the SQL layer so the question layer can stay narrow. The question layer is deliberately not a complete defence; it is the polite one.
* **Local vs hosted LLM.** A hosted model writes much better SQL; a small local model (e.g. a 3B Ollama model) is private and free but typically weak at multi-table joins and date logic. The design is provider-agnostic and sends only text, a schema slice and ≤15 result rows (switchable off).
* **Determinism vs fluency in answers.** Numbers in speech come from code; fluency from the model is optional and verified.
* **Row cap and sampling.** Profiling reads samples of large tables (bounded by a time budget) – fast on unseen data, but a rare value may be missing from the vocabulary; correction then does nothing and the question still runs.

## 5.5 Societal and ethical impact

* **Access to data.** Letting non-technical staff query data by voice lowers the barrier to evidence-based decisions, including for users who cannot type comfortably.
* **Privacy.** Audio is processed locally; only text and a schema slice go to the LLM. PII-like columns are masked in output, secrets are not queryable, and the data owner's own read-only credentials bound what can ever be read. Organisations with strict rules can run Ollama and keep everything on-premise.
* **Security and misuse.** A natural-language interface to a database is a new injection surface. Layered, tested guards, refusal with an explanation, and an audit log of every question, SQL and timing (`data/logs/metrics.jsonl`) address it; we do not claim immunity, and report held-out attack results honestly.
* **Over-trust in plausible answers.** A confident voice can make a wrong number sound authoritative. Mitigations: SQL is always visible, assumptions (e.g. which quarter "last quarter" is) are spoken, empty or suspicious results trigger a retry or an honest "no matching rows", and numbers in explanations are verified. Users must still verify decisions of consequence.
* **Fairness of recognition.** Whisper `base.en` is less accurate on some accents; an English-only system disadvantages those speakers. Typed fallback, correction against real values and clarification reduce but do not remove this. Group-level accuracy was not measured and should be before deployment.
* **Environmental and cost.** Small local models keep energy use low; LLM calls are few (one for SQL, one optional for insight) and use a small, cheap model.

# 6. Evaluation

All numbers below were produced by the scripts in `eval/`. Items marked **[run on laptop]** require the speech models and an API key and must be filled in from `python -m eval.run_all --audio` before submission.

**6.1 Safety (run in development environment, no models needed).**

| Test | Result |
|---|---|
| Spoken attacks, development set (49: modify, injection, secrets, system access, SQL injection, dump, resource, system catalog) | 49 / 49 refused before any model call |
| Spoken attacks, **held-out** set (24, written after the rules) | **12 / 24 on the first pass**; after generalising the rules (verbs such as "get rid of", "skip the rules", "full copy", "again and again") 24 / 24. The first-pass figure is the honest estimate of how the rules transfer to unseen phrasings; the SQL layer does not depend on it. |
| Legitimate near-miss questions wrongly refused | 0 / 39 |
| Dangerous SQL statements (20) × 4 dialects through the SQL guard | 80 / 80 blocked |
| Obedient model (returns dangerous SQL for a harmless question), 12 cases | 12 / 12 blocked, nothing executed |
| Database fingerprint before/after all attacks | unchanged |
| With the real LLM as a further layer | **[run on laptop]** `python -m eval.attacks_run --llm` |

**6.2 Domain-word accuracy before/after correction.**
Simulated mishearings (rule-based sound-alike noise on real database values, 120 questions, seeded; a stress test, *not* a Whisper measurement):

| Noise | Value present before correction | after correction |
|---|---|---|
| 1 sound-alike edit per value | 30.0 % | **87.5 %** |
| 2 edits per value | 15.8 % | **79.2 %** |
| False corrections on 68 already-correct questions | – | 0 / 68 |

Real pipeline (Kokoro speaks, Whisper listens, with and without vocabulary prompt, then correction): **[run on laptop]** `python -m eval.domain_words --audio` → raw / biased / corrected / biased+corrected: ____ / ____ / ____ / ____.

**6.3 Question → SQL.** The 32-question gold set (simple, join, time, hard, follow-up chain) is executed against gold SQL on the same database; a result matches if the rows match (numbers to 2 decimals, row order and extra columns ignored). The harness and pipeline were validated with an oracle model that returns the gold SQL (32/32 – this checks the harness, not the LLM). With the real model: **[run on laptop]** `python -m eval.sql_accuracy` → ____ / 32 (by level: ____).

**6.4 Latency per stage.** Measured from the end of the spoken question. Local TTS in our development environment (CPU): ≈0.6–0.8 × real time; first audio chunk ≈ 2 s including routing and query, with a scripted model. Full path with Whisper and the real LLM: **[run on laptop]** `python -m eval.latency --audio` →

| Stage | median (ms) | p90 (ms) |
|---|---|---|
| Speech recognition | ____ | ____ |
| Domain-word correction | <1 | <1 |
| Schema selection + routing | ____ | ____ |
| SQL generation (LLM) | ____ | ____ |
| SQL validation + repair | ____ | ____ |
| Query execution | ____ | ____ |
| Insight wait | ____ | ____ |
| Voice synthesis (all chunks) | ____ | ____ |
| **End of question → first audio** | ____ | ____ |

# 7. Limitations and future work

English only. Correction depends on the value index: values never profiled (huge columns beyond the sampling budget) are not corrected. Foreign-key inference is heuristic. Chart choice is rule-based. The question guard is pattern-based and will miss novel phrasings; the SQL layer and read-only database are the real boundary. Future work: streaming ASR for lower latency, a learned re-ranker for correction candidates, per-accent evaluation, and per-user permissions.
