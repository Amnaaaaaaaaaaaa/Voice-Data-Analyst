"""Question -> SQL. One LLM call that returns JSON: an answer query, a clarifying question, or a refusal."""
import datetime as dt
from dataclasses import dataclass, field

from .llm import LLM, LLMError, extract_json

DIALECT_NOTES = {
    "sqlite": "SQLite: no DATE_TRUNC/EXTRACT/INTERVAL/ILIKE. Use strftime('%Y-%m', col) for months, strftime('%Y', col) for years, "
              "date(col) for dates, julianday(a) - julianday(b) for day differences, || to concatenate. Dates are usually ISO text.",
    "duckdb": "DuckDB: DATE_TRUNC('month', col), EXTRACT(year FROM col), ILIKE, col::DATE, date_diff('day', a, b). CSV dates may be VARCHAR: use CAST(col AS TIMESTAMP).",
    "postgresql": "PostgreSQL: DATE_TRUNC('month', col), EXTRACT(YEAR FROM col), ILIKE, col::date, (a::date - b::date) for day differences. "
                  "Quote identifiers with capital letters (\"CustomerId\"). Text-typed dates need CAST(col AS TIMESTAMP).",
    "mysql": "MySQL: DATE_FORMAT(col, '%Y-%m'), YEAR(col), DATEDIFF(a, b), CONCAT().",
}

SYSTEM = """You are the SQL engine of a voice data analyst. A person asked a question out loud (it was transcribed by speech recognition, \
and obvious mishearings of names have already been corrected). Write ONE read-only SQL query that answers it.

Reply with JSON only, no prose, in exactly one of these shapes:
{"action":"sql","sql":"...","title":"short chart title","assumptions":["..."],"chart":"bar|line|none"}
{"action":"clarify","question":"one short spoken question","options":["option 1","option 2","option 3"]}
{"action":"refuse","reason":"short spoken reason"}

Rules:
- Use only tables and columns from the schema. Copy table/column names exactly (quote them if they have capitals or spaces).
- Exactly one SELECT (CTEs allowed). Never modify data. If the person asks to change/delete/create data, reveal secrets, or read files, answer {"action":"refuse"}.
- Prefer few, readable columns: a label column first, then the measure(s) with clear aliases (revenue, orders, avg_score ...). Round money/averages to 2 decimals.
- "Revenue" / "sales" means SUM(price) of the order-item rows (product revenue, freight excluded) unless the user says otherwise; use the same definition every time and say it in "assumptions". Never mix it with payment totals.
- If the schema has a translation / lookup table for a label column (e.g. category names in another language), join it and show the translated label, not the raw code.
- For "top/best/most" return a ranking with ORDER BY ... DESC and LIMIT (default 10 unless a number is said).
- Over time: group by month (or year/quarter if asked), ordered chronologically.
- When counting or ranking people/entities, use the stable real-world identifier if the schema has one (e.g. a column named *unique_id), not a per-transaction id, and show a readable name/label column when available.
- When ranking by an average, rate or ratio, only include groups with enough data (e.g. HAVING COUNT(*) >= 10, or a sensible minimum for the table size) so one-off values do not win, and say the minimum in "assumptions".
- Count distinct entities (COUNT(DISTINCT id)) when a join could repeat rows. Use LEFT JOIN when zero counts matter.
- Relative dates: never use now()/today. Use the reference dates given below as literals, and mention them in "assumptions".
- Values in the person's words that were matched to stored values are given in VALUE HINTS: use the stored spelling exactly.
- If the question is too vague to answer well (no clear measure for "best", no clear period for "recently", several possible meanings) \
and you cannot pick a sensible default, ask ONE clarifying question with 2-4 short options. Prefer a sensible default plus an assumption when the meaning is fairly clear.
- If the question cannot be answered from this data, return {"action":"refuse","reason":"..."} explaining what is missing.
"""

FEWSHOT = """Example (SQLite):
Q: how many customers are there in each state, top five
{"action":"sql","sql":"SELECT customer_state AS state, COUNT(DISTINCT customer_unique_id) AS customers FROM customers GROUP BY customer_state ORDER BY customers DESC LIMIT 5","title":"Customers by state (top 5)","assumptions":[],"chart":"bar"}
Example (follow-up, previous SQL given):
Previous: SELECT strftime('%Y', o.order_purchase_timestamp) AS year, COUNT(*) AS orders FROM orders o GROUP BY 1 ORDER BY 1
Q: now break it down by month for 2018
{"action":"sql","sql":"SELECT strftime('%Y-%m', o.order_purchase_timestamp) AS month, COUNT(*) AS orders FROM orders o WHERE strftime('%Y', o.order_purchase_timestamp) = '2018' GROUP BY 1 ORDER BY 1","title":"Orders per month, 2018","assumptions":[],"chart":"line"}"""


def _qstart(d: dt.date, months: int) -> dt.date:
    y, m = d.year, d.month + months
    y += (m - 1) // 12
    m = (m - 1) % 12 + 1
    return dt.date(y, m, 1)


def periods(anchor: dt.date) -> dict:
    """Explicit date ranges for relative expressions, relative to the data's latest date (latest COMPLETE periods)."""
    first_this_month = dt.date(anchor.year, anchor.month, 1)
    last_month_start = _qstart(first_this_month, -1)
    q0 = (anchor.month - 1) // 3 * 3 + 1
    this_q = dt.date(anchor.year, q0, 1)
    last_q_start = _qstart(this_q, -3)
    # is the anchor month the last day of its period? then that period counts as complete
    nxt = anchor + dt.timedelta(days=1)
    if nxt.month != anchor.month:
        month_start, month_end = first_this_month, nxt
        last_month = (month_start, month_end, month_start.strftime("%B %Y"))
        if nxt.month in (1, 4, 7, 10):
            last_q_start, this_q = this_q, nxt
    else:
        last_month = (last_month_start, first_this_month, last_month_start.strftime("%B %Y"))
    lq_end = _qstart(last_q_start, 3)
    ly = anchor.year - 1
    return {
        "today": anchor.isoformat(),
        "last_month": (last_month[0].isoformat(), last_month[1].isoformat(), last_month[2]),
        "last_quarter": (last_q_start.isoformat(), lq_end.isoformat(), f"Q{(last_q_start.month - 1) // 3 + 1} {last_q_start.year}"),
        "last_year": (f"{ly}-01-01", f"{anchor.year}-01-01", str(ly)),
        "year_to_date": (f"{anchor.year}-01-01", (anchor + dt.timedelta(days=1)).isoformat(), f"{anchor.year} so far"),
        "last_30_days": ((anchor - dt.timedelta(days=30)).isoformat(), (anchor + dt.timedelta(days=1)).isoformat(), "the last 30 days"),
    }


def periods_text(profile) -> tuple[str, dict | None]:
    a = profile.anchor
    if not a:
        return "No date column was found; if the question needs a relative date, ask which period.", None
    try:
        d = dt.date.fromisoformat(str(a["max"])[:10])
    except ValueError:
        return "", None
    p = periods(d)
    txt = (f"REFERENCE DATES (data in {a['table']}.{a['column']} ends {a['max'][:10]}; treat that as 'today'; ranges are start inclusive, end exclusive):\n"
           f"  last month = {p['last_month'][0]} to {p['last_month'][1]} ({p['last_month'][2]})\n"
           f"  last quarter = {p['last_quarter'][0]} to {p['last_quarter'][1]} ({p['last_quarter'][2]})\n"
           f"  last year = {p['last_year'][0]} to {p['last_year'][1]} ({p['last_year'][2]})\n"
           f"  this year so far = {p['year_to_date'][0]} to {p['year_to_date'][1]}\n"
           f"  last 30 days = {p['last_30_days'][0]} to {p['last_30_days'][1]}")
    return txt, p


@dataclass
class NLResult:
    action: str                         # sql | clarify | refuse
    sql: str = ""
    title: str = ""
    assumptions: list = field(default_factory=list)
    chart: str = ""
    question: str = ""
    options: list = field(default_factory=list)
    reason: str = ""
    raw: str = ""


def hint_lines(hits: list, source_id: str) -> str:
    out = []
    for h in hits:
        if h.kind == "partial":
            out.append(f"- '{h.span}' may be part of: {', '.join(repr(c) for c in h.candidates[:5])}")
            continue
        locs = [l for l in h.locations if l.source == source_id][:3]
        if not locs:
            continue
        where = ", ".join(f"{l.table}.{l.column}" for l in locs)
        sp = f" (stored spellings: {', '.join(repr(s) for s in h.spellings[:3])})" if len(h.spellings) > 1 else ""
        out.append(f"- '{h.span}' -> stored value {h.value!r} in {where}{sp}" + ("  [heard differently; corrected]" if h.changed else ""))
    return "\n".join(out)


def build_prompt(question: str, selection, profile, dialect: str, hits: list, previous: dict | None, extra_user: str = "") -> str:
    ptxt, _ = periods_text(profile)
    parts = [f"DIALECT: {dialect}. {DIALECT_NOTES.get(dialect, '')}", "SCHEMA:\n" + selection.schema_text, ptxt]
    hl = hint_lines(hits, profile.source_id)
    if hl:
        parts.append("VALUE HINTS:\n" + hl)
    if previous:
        parts.append(f"PREVIOUS QUESTION: {previous['question']}\nPREVIOUS SQL: {previous['sql']}\n"
                     "This new question may be a follow-up that modifies the previous query (keep its filters and measure unless the person changes them). "
                     "If it is self-contained, ignore the previous query.")
    parts.append(FEWSHOT)
    if extra_user:
        parts.append(extra_user)
    parts.append(f"QUESTION: {question}")
    return "\n\n".join(p for p in parts if p)


def generate(llm: LLM, question: str, selection, profile, dialect: str, hits: list, previous: dict | None = None,
             extra_user: str = "") -> NLResult:
    raw = llm.complete(SYSTEM, build_prompt(question, selection, profile, dialect, hits, previous, extra_user), max_tokens=900)
    return parse(raw)


def parse(raw: str) -> NLResult:
    try:
        j = extract_json(raw)
    except Exception as e:  # noqa: BLE001
        # some models answer with a bare SQL statement
        txt = raw.strip().strip("`")
        if txt.lower().startswith(("select", "with")):
            return NLResult("sql", sql=txt.rstrip(";"), raw=raw)
        raise LLMError(f"The model did not return valid JSON: {raw[:160]!r}") from e
    act = str(j.get("action", "")).lower()
    if act == "sql" or (not act and j.get("sql")):
        return NLResult("sql", sql=str(j.get("sql", "")).strip().rstrip(";"), title=str(j.get("title", "")),
                        assumptions=[str(a) for a in (j.get("assumptions") or [])], chart=str(j.get("chart", "")), raw=raw)
    if act == "clarify":
        return NLResult("clarify", question=str(j.get("question", "Could you be more specific?")),
                        options=[str(o) for o in (j.get("options") or [])][:4], raw=raw)
    if act == "refuse":
        return NLResult("refuse", reason=str(j.get("reason", "I can't answer that from this data.")), raw=raw)
    raise LLMError(f"Unknown action in model reply: {raw[:160]!r}")