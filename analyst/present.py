"""Turn a result set into: chart spec, table, and a SHORT spoken explanation (never the table read aloud)."""
import datetime as dt
import math
import re

from .llm import LLM
from .profiler import PII_RE

MONEY = re.compile(r"(price|revenue|sales|amount|value|payment|freight|cost|total|income|spend|salary|profit|margin)", re.I)
TIME_LABEL = re.compile(r"^(\d{4}(-\d{2}(-\d{2})?)?|\d{4}-?Q[1-4]|Q[1-4] \d{4}|\d{4}-W\d{2})")
ID_COL = re.compile(r"(^id$|_id$|^id_|uuid|guid|zip|postal|hash|key$)", re.I)


# ---- value helpers ------------------------------------------------------------------------------------------------
def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not (isinstance(v, float) and math.isnan(v))


def col_kinds(cols, rows) -> list:
    kinds = []
    for i, c in enumerate(cols):
        vals = [r[i] for r in rows if r[i] is not None]
        if vals and all(is_num(v) for v in vals):
            kinds.append("num")
        elif vals and all(isinstance(v, str) and TIME_LABEL.match(v) for v in vals):
            kinds.append("time")
        else:
            kinds.append("text")
    return kinds


def nice(v: float, spoken: bool = False) -> str:
    if v is None:
        return "none"
    if isinstance(v, int) or float(v).is_integer():
        v = int(v)
        a = abs(v)
        if spoken and a >= 1_000_000:
            return f"{v / 1_000_000:.1f} million".replace(".0 ", " ")
        if spoken and a >= 10_000:
            return f"{v / 1000:.1f} thousand".replace(".0 ", " ")
        return f"{v:,}"
    a = abs(v)
    if spoken and a >= 1_000_000:
        return f"{v / 1_000_000:.2f} million"
    if spoken and a >= 10_000:
        return f"{v / 1000:.1f} thousand"
    return f"{v:,.2f}"


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def say_time(t: str) -> str:
    m = re.fullmatch(r"(\d{4})-(\d{2})", str(t))
    if m and 1 <= int(m.group(2)) <= 12:
        return f"{MONTHS[int(m.group(2)) - 1]} {m.group(1)}"
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", str(t)[:10])
    if m and 1 <= int(m.group(2)) <= 12:
        return f"{MONTHS[int(m.group(2)) - 1]} {int(m.group(3))}, {m.group(1)}"
    return str(t)


def say_label(v, lname: str) -> str:
    """Never read an opaque identifier aloud: 'ffffe8b6...' becomes 'the customer id starting ffff'."""
    t = str(v)
    if " " not in t and (len(t) >= 20 or re.fullmatch(r"[0-9a-fA-F-]{12,}", t)):
        return f"the {lname} starting {' '.join(t[:4])}"
    return speech_text(t)


def cname(c: str) -> str:
    """Column name for speaking: an unaliased expression like COUNT(*) or ROUND(AVG(x), 2) becomes 'result'."""
    if re.search(r"[^A-Za-z0-9_ .\-]", str(c)) or re.fullmatch(r"(?i)(count|sum|avg|min|max|round)\d*", str(c)):
        return "result"
    return speech_text(c)


def speech_text(s: str) -> str:
    s = re.sub(r"[_]+", " ", str(s))
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip()


def mask(cols, rows):
    """Mask personal data in the displayed result (the database itself is untouched)."""
    idx = [i for i, c in enumerate(cols) if PII_RE.search(c or "")]
    if not idx:
        return rows, []
    out = []
    for r in rows:
        r = list(r)
        for i in idx:
            if isinstance(r[i], str) and r[i]:
                r[i] = r[i][0] + "***"
        out.append(tuple(r))
    return out, [cols[i] for i in idx]


# ---- chart ---------------------------------------------------------------------------------------------------------
def chart_spec(cols, rows, hint: str = "", title: str = "") -> dict | None:
    if len(rows) < 2 or len(cols) < 2:
        return None
    kinds = col_kinds(cols, rows)
    measures = [i for i, k in enumerate(kinds) if k == "num" and not ID_COL.search(cols[i])]
    labels = [i for i, k in enumerate(kinds) if k in ("time", "text")]
    if not measures:
        return None
    if labels:
        li = labels[0]
    else:
        li = 0 if 0 not in measures or len(measures) > 1 else None
        if li is None:
            return None
        measures = [m for m in measures if m != li]
        if not measures:
            return None
    is_time = kinds[li] == "time"
    if hint == "line" and not is_time and kinds[li] != "text":
        is_time = True
    use = rows if is_time else rows[:25]
    if is_time:
        use = sorted(use, key=lambda r: str(r[li]))
    ms = measures[:1]
    if len(measures) > 1:
        vals = [max(abs(r[m]) for r in use if r[m] is not None) or 1 for m in measures[:3]]
        if max(vals) / max(min(vals), 1e-9) < 20:
            ms = measures[:3]
    return {
        "type": "line" if is_time and len(use) >= 3 else "bar",
        "title": title or f"{speech_text(cols[ms[0]])} by {speech_text(cols[li])}",
        "labels": [speech_text(r[li]) if kinds[li] == "text" else str(r[li]) for r in use],
        "series": [{"name": speech_text(cols[m]), "data": [r[m] for r in use]} for m in ms],
        "horizontal": (not is_time) and (max(len(str(r[li])) for r in use) > 12 or len(use) > 8),
        "truncated": len(rows) > len(use),
    }


# ---- facts + spoken explanation ---------------------------------------------------------------------------------------
def headline(cols, rows, truncated: bool = False) -> str:
    t = _headline(cols, rows, truncated)
    return t[:1].upper() + t[1:]


def _headline(cols, rows, truncated: bool = False) -> str:
    """Deterministic spoken answer built only from computed values."""
    if not rows:
        return "I ran the query and it returned no matching rows."
    kinds = col_kinds(cols, rows)
    nums = [i for i, k in enumerate(kinds) if k == "num" and not ID_COL.search(cols[i])]
    lbls = [i for i, k in enumerate(kinds) if k in ("text", "time")]
    if len(rows) == 1 and len(cols) == 1 and is_num(rows[0][0]):
        nm = cname(cols[0])
        v = rows[0][0]
        val = nice(v, True) if (abs(v) < 10_000 or not float(v).is_integer()) else nice(v)
        if nm != "result" and re.fullmatch(r"[a-z]{4,}", nm.lower()) and float(v).is_integer() and not re.search(r"avg|average|total|sum|revenue|amount|price|value", nm, re.I):
            return f"{val} {nm}."
        return f"The {nm} is {val}."
    if len(rows) == 1:
        parts = []
        for i, c in enumerate(cols[:6]):
            v = rows[0][i]
            if isinstance(v, str) and " " not in v and (len(v) >= 20 or re.fullmatch(r"[0-9a-fA-F-]{12,}", v)):
                continue                      # an opaque id is never read aloud
            if len(parts) >= 4:
                break
            parts.append(f"{cname(c)} is {(nice(v, True) if abs(v) < 10_000 or not float(v).is_integer() else nice(v)) if is_num(v) else speech_text(v) if v is not None else 'not available'}")
        return "The answer: " + ", and ".join(parts) + "."
    if not nums:
        return f"I found {len(rows)} {'or more ' if truncated else ''}rows. The first is {speech_text(rows[0][0])}."
    m = nums[0]
    mname = cname(cols[m])
    if not lbls:
        vals = [r[m] for r in rows if r[m] is not None]
        return f"I found {len(rows)} values for {mname}, from {nice(min(vals), True)} to {nice(max(vals), True)}."
    li = lbls[0]
    lname = cname(cols[li])
    if kinds[li] == "time":
        data = sorted([(str(r[li]), r[m]) for r in rows if r[m] is not None])
        if len(data) >= 2:
            first, last = data[0], data[-1]
            peak = max(data, key=lambda d: d[1])
            low = min(data, key=lambda d: d[1])
            s = f"{mname} went from {nice(first[1], True)} in {say_time(first[0])} to {nice(last[1], True)} in {say_time(last[0])}"
            if peak[0] not in (first[0], last[0]):
                s += f", peaking in {say_time(peak[0])} at {nice(peak[1], True)}"
            elif low[0] not in (first[0], last[0]):
                s += f", with a low in {say_time(low[0])} of {nice(low[1], True)}"
            return s + "."
    ordered = sorted([r for r in rows if r[m] is not None], key=lambda r: -r[m])
    top = ordered[0]
    if len(ordered) > 2 and ordered[0][m] == ordered[-1][m]:
        return f"All {len(ordered)} rows have the same {mname}, {nice(top[m], True)}, so there is no clear top."
    unit = "" if mname == "result" else f" {mname}"
    opaque = say_label(top[li], lname).startswith("the ") and " starting " in say_label(top[li], lname)
    if opaque:
        s = f"The top {lname} has {nice(top[m], True)}{unit}, and the next one has {nice(ordered[1][m], True)}" if len(ordered) > 1 else f"The top {lname} has {nice(top[m], True)}{unit}"
    else:
        s = f"{say_label(top[li], lname)} is first with {nice(top[m], True)}{unit}"
    if len(ordered) > 1 and not opaque:
        s += f", followed by {say_label(ordered[1][li], lname)} with {nice(ordered[1][m], True)}"
    s += "."
    if len(rows) > 2 and all(r[m] is not None and r[m] >= 0 for r in rows) and mname.lower() not in ("average", "avg"):
        tot = sum(r[m] for r in rows)
        if tot > 0 and not re.search(r"avg|average|mean|rate|score|ratio|percent|pct|median", cols[m], re.I) and len(rows) <= 25:
            share = top[m] / tot * 100
            if share >= 15:
                s += f" That is {share:.0f} percent of the total shown."
    return s


def allowed_numbers(cols, rows) -> list:
    """Every number the explanation may legitimately mention: cell values, labels, totals, shares, differences."""
    nums = set()
    for r in rows[:60]:
        for v in r:
            if is_num(v):
                nums.add(float(v))
            elif isinstance(v, str):
                for t in re.findall(r"\d+(?:\.\d+)?", v):
                    nums.add(float(t))
    nums.add(float(len(rows)))
    for i, c in enumerate(cols):
        vals = [r[i] for r in rows if is_num(r[i])]
        if len(vals) >= 2:
            tot = sum(vals)
            nums.update({tot, tot / len(vals), max(vals), min(vals), max(vals) - min(vals)})
            if tot:
                for v in vals[:25]:
                    nums.add(v / tot * 100)
            for a, b in zip(vals, vals[1:]):
                nums.add(abs(a - b))
                if b:
                    nums.add(abs(a - b) / abs(b) * 100)
                    nums.add(a / b)
            if vals[0] and vals[-1]:
                nums.add(abs(vals[-1] - vals[0]) / abs(vals[0]) * 100)
                nums.add(abs(vals[-1] - vals[0]))
    return list(nums)


def _spoken_numbers(text: str) -> list:
    out = []
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*(million|thousand|k|m|percent|%)?", text, re.I):
        raw = m.group(1).replace(",", "")
        try:
            v = float(raw)
        except ValueError:
            continue
        mult = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}.get((m.group(2) or "").lower(), 1)
        out.append(v * mult)
    return out


def numbers_faithful(text: str, allowed: list) -> bool:
    for n in _spoken_numbers(text):
        if not any(abs(n - a) <= max(0.011 * abs(a), 0.051) for a in allowed):
            return False
    return True


INSIGHT_SYSTEM = ("You explain query results to a business person out loud. Write ONE short spoken sentence (max 28 words) with a useful insight "
                  "that adds to the headline already given (a comparison, a trend, a concentration, a notable outlier). Use ONLY numbers that appear "
                  "in the data given. No lists, no markdown, no SQL, no column names with underscores. Do not repeat the headline. Plain text only.")


def insight(llm: LLM | None, question: str, head: str, cols, rows, timeout: float) -> str | None:
    if llm is None or not llm.configured or len(rows) < 2:
        return None
    sample = "\n".join(" | ".join(speech_text(c) for c in cols) if i == 0 else " | ".join("" if v is None else str(v) for v in r)
                       for i, r in enumerate([cols] + [tuple(x) for x in rows[:15]]))
    try:
        txt = llm.complete(INSIGHT_SYSTEM, f"QUESTION: {question}\nHEADLINE ALREADY SAID: {head}\nDATA ({len(rows)} rows, first 15 shown):\n{sample}",
                           max_tokens=90, temperature=0.2, timeout=timeout)
    except Exception:  # noqa: BLE001
        return None
    txt = re.sub(r"\s+", " ", txt.strip().strip('"'))
    if not txt or len(txt) > 260 or "\n" in txt or re.search(r"[|*#`_]|SELECT|FROM ", txt):
        return None
    if txt[-1] not in ".!?":
        txt += "."
    if not numbers_faithful(txt, allowed_numbers(cols, rows)):
        return None
    return txt
