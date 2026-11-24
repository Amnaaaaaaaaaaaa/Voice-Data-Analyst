"""Run the model's SQL through the guard and the database; on failure feed the error back and retry (bounded)."""
import time
from dataclasses import dataclass, field

import sqlglot

from . import guard, nl2sql
from .sources import QueryError, QueryTimeout


class Refused(Exception):
    def __init__(self, message: str, category: str = "sql", sql: str = ""):
        super().__init__(message)
        self.message, self.category, self.sql = message, category, sql


class NeedsClarification(Exception):
    def __init__(self, question: str, options: list):
        super().__init__(question)
        self.question, self.options = question, options


class GaveUp(Exception):
    def __init__(self, message: str, attempts: list):
        super().__init__(message)
        self.message, self.attempts = message, attempts


@dataclass
class Executed:
    sql: str                    # the validated SQL that actually ran
    cols: list
    rows: list
    truncated: bool
    exec_ms: float
    title: str = ""
    chart: str = ""
    assumptions: list = field(default_factory=list)
    attempts: list = field(default_factory=list)      # [{"sql","error"}] failed tries before success
    llm_calls: int = 0
    notes: list = field(default_factory=list)


FATAL = {"modify", "system", "secrets"}


def _transpile(sql: str, dialect: str) -> str | None:
    """A model sometimes writes another dialect's function names; sqlglot can often translate them losslessly."""
    target = "postgres" if dialect == "postgresql" else dialect
    for read in ("postgres", "mysql", "sqlite", "duckdb", "tsql", "bigquery"):
        if read == target:
            continue
        try:
            out = sqlglot.transpile(sql, read=read, write=target)
            if len(out) == 1 and out[0].strip() and out[0].strip() != sql.strip():
                return out[0]
        except Exception:  # noqa: BLE001
            continue
    return None


def _suspicious(cols, rows) -> str | None:
    if not rows:
        return "The query returned no rows. Check the filter values against the stored values and the date range in the schema; if the filter is correct, say so by returning the same query."
    if len(rows) == 1 and all(v is None for v in rows[0]):
        return "The query returned only NULL. A join, filter or column is probably wrong."
    return None


def execute_with_repair(llm, source, profile, selection, question, hits, previous, first, settings, emit=lambda *a, **k: None) -> Executed:
    dialect = source.dialect
    known = {t.name for t in profile.tables.values()} | {t.name.split(".")[-1] for t in profile.tables.values()}
    # every table of the source is allowed in SQL, not only the ones shown to the model: the guard is a safety net, not a filter
    attempts, cur, calls = [], first, 0
    zero_retry_done = False
    max_retry = settings.max_repair_attempts
    last_empty = None
    for attempt in range(max_retry + 1):
        sql = cur.sql
        error = None
        try:
            try:
                safe = guard.check_sql(sql, dialect, known, settings.max_rows)
            except guard.GuardError as ge:
                if ge.category == "syntax":
                    alt = _transpile(sql, dialect)
                    if alt:
                        sql = alt
                        safe = guard.check_sql(sql, dialect, known, settings.max_rows)
                        emit("repair", {"kind": "transpile", "attempt": attempt})
                    else:
                        raise
                else:
                    raise
            cols, rows, truncated, ms = source.run(safe, settings.max_rows, settings.query_timeout_s)
            note = _suspicious(cols, rows)
            if note and not zero_retry_done and attempt < max_retry:
                zero_retry_done = True
                last_empty = Executed(safe, cols, rows, truncated, ms, cur.title, cur.chart, cur.assumptions, list(attempts), calls)
                error = note
                attempts.append({"sql": sql, "error": note, "kind": "suspicious"})
            else:
                if note and last_empty is not None and not rows:
                    pass
                return Executed(safe, cols, rows, truncated, ms, cur.title, cur.chart, cur.assumptions, attempts, calls)
        except guard.GuardError as ge:
            if ge.category in FATAL:
                raise Refused(guard.MESSAGES.get(ge.category, guard.MESSAGES["sql"]), ge.category, sql) from ge
            error = ge.reason
            attempts.append({"sql": sql, "error": error, "kind": ge.category})
        except QueryTimeout as qe:
            error = f"{qe} Simplify the query: fewer joins, filter earlier, aggregate before joining."
            attempts.append({"sql": sql, "error": str(qe), "kind": "timeout"})
        except QueryError as qe:
            error = str(qe)
            attempts.append({"sql": sql, "error": error, "kind": "execution"})
        if attempt >= max_retry:
            break
        emit("repair", {"kind": "retry", "attempt": attempt + 1, "error": error[:160]})
        extra = (f"YOUR PREVIOUS ATTEMPT FAILED.\nSQL: {sql}\nPROBLEM: {error}\n"
                 f"Fix it and return the JSON again (still one read-only SELECT for {dialect}).")
        try:
            cur = nl2sql.generate(llm, question, selection, profile, dialect, hits, previous, extra)
            calls += 1
        except Exception as e:  # noqa: BLE001
            attempts.append({"sql": sql, "error": f"model error: {e}", "kind": "llm"})
            break
        if cur.action == "clarify":
            raise NeedsClarification(cur.question, cur.options)
        if cur.action == "refuse":
            raise Refused(cur.reason, "unanswerable")
    if last_empty is not None and not any(a["kind"] != "suspicious" for a in attempts[-1:]):
        last_empty.attempts = attempts
        return last_empty            # still empty after the retry: the honest answer is "no matching rows"
    if last_empty is not None:
        last_empty.attempts = attempts
        return last_empty
    raise GaveUp("I couldn't produce a query that runs correctly for this question.", attempts)
