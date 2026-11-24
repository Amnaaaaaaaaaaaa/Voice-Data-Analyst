# Viva guide – be ready to explain these

**One-minute story.** Mic → local Whisper → *correct names against real DB values* → pick the relevant tables → LLM writes SQL → *AST guard* → read-only run → retry on error → chart/table/SQL → short spoken headline from real numbers.

## Questions you will probably get
1. **Why correct words before SQL instead of letting the LLM fix them?** The LLM has never seen the stored values; we have. We match spans by spelling + Metaphone (sound) against the value index built at connect time (`correction.py`). Score = ½ edit + ½ phonetic. Thresholds depend on length; exceptions stop false fixes (common words, inflections, two words → one different word).
2. **How do you stop "delete everything"?** Three layers: `guard.check_question` (spoken), `guard.check_sql` (sqlglot AST: one SELECT, known tables, function blocklist, regenerated text, LIMIT) and a read-only DB connection with timeout. Read-only alone is not enough: PostgreSQL superuser can still `pg_read_file`.
3. **Where is the LLM used? What is sent?** SQL generation and one optional insight sentence. Sent: question text, a schema slice with value domains, value hints, ≤15 result rows for the insight (can be disabled). Audio never leaves.
4. **How does it work on a database it has never seen?** `profiler.py`: reflection, row counts, value domains, FK inference when none declared, reference date. `schema_select.py` picks tables by names/synonyms/heard values, joins via FK paths.
5. **What is self-repair?** `repair.py`: on error/timeout/empty result send the reason back, max 3 retries, then admit failure. Empty result → one retry, then "no matching rows".
6. **When do you ask a clarifying question?** `clarify.py`: vague ranking without a measure, vague time, ambiguous heard value, ambiguous source, or the model asks. Max 2 rounds, then it commits and states its assumption.
7. **How are follow-ups handled?** `looks_like_followup` + previous question/SQL in the prompt; previous tables stay in the schema slice.
8. **How do you measure things?** `eval/`: domain-word accuracy before/after (simulated and real audio), per-stage latency from end of question, attack sets (dev + held-out), execution accuracy vs gold SQL. Know your own numbers.
9. **What are the limits?** English only; correction needs the value to be in the index; question guard is pattern-based (held-out first pass was 12/24, then fixed – say so); FK inference heuristic.
10. **Why Whisper base.en / Kokoro?** Local, CPU-fast enough, good quality; rejected cloud (not allowed), larger Whisper (slower for little gain once correction exists), browser speech API (sends audio out).

## Code you must be able to walk through
`pipeline.py::_turn` (the numbered steps) · `correction.py::correct` · `guard.py::check_sql` · `repair.py::execute_with_repair` · `present.py::headline` and `numbers_faithful` · `nl2sql.py::periods`.

## Prompts you must be able to explain
`nl2sql.SYSTEM` (JSON actions, rules, assumptions), the reference-date block, `present.INSIGHT_SYSTEM`.
