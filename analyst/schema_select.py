"""
Schema understanding at question time: which source, which tables, which columns.

A real database can have hundreds of tables; sending all of them to the model is slow, expensive and makes it worse
at picking the right one. We score every table/column against the question (names, stems, a small generic synonym map,
and above all the VALUES the question mentions, which domain correction has already located), keep the best few, and
add the bridge tables needed to join them (shortest path over declared or inferred foreign keys).
"""
import re
from dataclasses import dataclass, field

from .correction import norm
from .profiler import Profile, TableInfo

STOP = set("""a an the of in on at for to from by with and or is are was were be been being do does did how many much what which who whom
whose when where why show me give list tell display get find count total number top bottom most least highest lowest best worst
per each every all any some than then that this those these it its their there have has had can could would should please
i you we they my our your us also now just only about between over under into out up down more less last first next""".split())

SYNONYMS = {  # question word -> column/table name fragments it usually refers to (kept generic, not Olist specific)
    "revenue": ["price", "amount", "total", "payment", "value", "sales", "revenue", "unitprice", "subtotal"],
    "sales": ["price", "amount", "total", "payment", "value", "sales", "revenue", "unitprice"],
    "income": ["price", "amount", "total", "payment", "value", "revenue"],
    "spend": ["price", "amount", "total", "payment", "value", "cost"],
    "spent": ["price", "amount", "total", "payment", "value", "cost"],
    "spending": ["price", "amount", "total", "payment", "value", "cost"],
    "cost": ["price", "cost", "amount", "freight", "shipping"],
    "price": ["price", "amount", "unitprice", "cost"],
    "shipping": ["freight", "shipping", "delivery", "carrier"],
    "freight": ["freight", "shipping"],
    "late": ["delivered", "estimated", "delivery", "due", "shipped"],
    "delay": ["delivered", "estimated", "delivery", "due"],
    "delayed": ["delivered", "estimated", "delivery", "due"],
    "delivery": ["delivered", "estimated", "delivery", "shipped", "carrier"],
    "rating": ["score", "rating", "stars", "review"],
    "ratings": ["score", "rating", "stars", "review"],
    "review": ["review", "score", "comment", "rating"],
    "reviews": ["review", "score", "comment", "rating"],
    "satisfaction": ["score", "review", "rating"],
    "category": ["category", "type", "genre", "class", "segment", "department"],
    "categories": ["category", "type", "genre", "class", "segment", "department"],
    "region": ["state", "region", "country", "city", "province", "territory"],
    "location": ["city", "state", "country", "zip", "region"],
    "area": ["city", "state", "region", "zip"],
    "customer": ["customer", "client", "buyer", "account"],
    "customers": ["customer", "client", "buyer", "account"],
    "buyer": ["customer", "buyer"],
    "seller": ["seller", "vendor", "supplier", "merchant"],
    "sellers": ["seller", "vendor", "supplier", "merchant"],
    "vendor": ["seller", "vendor", "supplier"],
    "product": ["product", "item", "sku", "goods", "track", "album"],
    "products": ["product", "item", "sku", "goods", "track", "album"],
    "item": ["item", "product", "line"],
    "items": ["item", "product", "line"],
    "order": ["order", "purchase", "invoice", "sale"],
    "orders": ["order", "purchase", "invoice", "sale"],
    "purchase": ["order", "purchase", "invoice"],
    "date": ["date", "time", "timestamp", "created", "purchase"],
    "month": ["date", "time", "timestamp", "created", "purchase"],
    "year": ["date", "time", "timestamp", "created", "purchase"],
    "quarter": ["date", "time", "timestamp", "created", "purchase"],
    "week": ["date", "time", "timestamp", "created", "purchase"],
    "day": ["date", "time", "timestamp", "created", "purchase"],
    "time": ["date", "time", "timestamp"],
    "payment": ["payment", "pay", "installment", "method", "type"],
    "installments": ["installment"],
    "employee": ["employee", "staff", "rep", "agent"],
    "employees": ["employee", "staff", "rep", "agent"],
    "staff": ["employee", "staff"],
    "salary": ["salary", "pay", "wage"],
    "size": ["size", "weight", "length", "height", "width"],
    "weight": ["weight"],
    "photos": ["photo", "image"],
    "name": ["name", "title"],
}


def stem(w: str) -> str:
    w = w.lower()
    for suf, rep in (("ies", "y"), ("sses", "ss"), ("ches", "ch"), ("shes", "sh"), ("xes", "x"), ("ses", "s")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            return w[:-len(suf)] + rep
    if w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        return w[:-1]
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) > len(suf) + 3:
            return w[:-len(suf)]
    return w


def words(text: str) -> list:
    return re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())


def name_tokens(ident: str) -> set:
    return {stem(w) for w in words(ident) if w}


@dataclass
class Selection:
    source_id: str
    tables: list                    # TableInfo, in join-friendly order
    scores: dict = field(default_factory=dict)
    schema_text: str = ""
    score: float = 0.0              # source level score used for routing
    reasons: list = field(default_factory=list)
    name_hit: bool = False      # a table name was spoken ("customers")
    value_hit: bool = False     # a stored value was spoken ("sao paulo")


def _q_tokens(question: str) -> list:
    out = []
    for w in words(question):
        if w in STOP or w.isdigit() or len(w) < 2:
            continue
        out.append(w)
    return out


def _col_score(col, qstems: set, qwords: list) -> float:
    toks = name_tokens(col.name)
    s = 0.0
    if toks & qstems:
        s += 3 * len(toks & qstems) / len(toks) + 1
    for w in qwords:
        for frag in SYNONYMS.get(w, []):
            if frag in col.name.lower().replace("_", ""):
                s += 1.2
                break
    return s


def score_tables(profile: Profile, question: str, hits: list) -> dict:
    qwords = _q_tokens(question)
    qstems = {stem(w) for w in qwords}
    scores = {}
    for t in profile.tables.values():
        s = 0.0
        ttoks = name_tokens(t.name.split(".")[-1])
        if ttoks & qstems:
            s += 6 * len(ttoks & qstems) / len(ttoks)
        for w in qwords:
            for frag in SYNONYMS.get(w, [])[:2]:      # only the primary synonyms count for table names
                if frag in t.name.lower().replace("_", ""):
                    s += 2
                    break
        cs = sorted((_col_score(c, qstems, qwords) for c in t.columns), reverse=True)
        s += sum(cs[:3])
        # categorical values spoken in the question (e.g. 'delivered' lives in orders.order_status)
        ql = " " + " ".join(words(question)) + " "
        for c in t.columns:
            for v in c.domain or []:
                vv = " ".join(words(str(v)))
                if vv and len(vv) > 2 and f" {vv} " in ql:
                    s += 4
        scores[t.name] = s
    for h in hits:
        for loc in h.locations:
            if loc.source == profile.source_id and loc.table in scores:
                scores[loc.table] += 8 if h.kind in ("exact", "fuzzy") else 3
    return scores


def _graph(profile: Profile) -> dict:
    g = {n: set() for n in profile.tables}
    for t in profile.tables.values():
        for fk in t.fks:
            if fk.ref_table in g:
                g[t.name].add(fk.ref_table)
                g[fk.ref_table].add(t.name)
    return g


def _path(g, a, b, banned=()):
    if a == b:
        return [a]
    prev, seen, q = {}, {a}, [a]
    while q:
        cur = q.pop(0)
        for nb in g.get(cur, ()):
            if nb in seen or nb in banned:
                continue
            seen.add(nb)
            prev[nb] = cur
            if nb == b:
                path = [b]
                while path[-1] != a:
                    path.append(prev[path[-1]])
                return path[::-1]
            q.append(nb)
    return None


def select(profile: Profile, question: str, hits: list, max_tables: int = 7, force_tables: list | None = None) -> Selection:
    scores = score_tables(profile, question, hits)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    chosen = [n for n, s in ranked if s >= 3][:4]
    if force_tables:
        for n in force_tables:
            if n in profile.tables and n not in chosen:
                chosen.append(n)
    if not chosen:
        # nothing matched: fall back to the largest tables so the model can still try (or ask to clarify)
        chosen = [t.name for t in sorted(profile.tables.values(), key=lambda t: -(t.row_count or 0))[:4]]
    g = _graph(profile)
    final = list(chosen)
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            p = _path(g, chosen[i], chosen[j])
            if p and len(p) <= 4:
                for n in p:
                    if n not in final:
                        final.append(n)
    # keep the strongest if too many
    final = sorted(final, key=lambda n: (n not in chosen, -scores.get(n, 0)))[:max_tables]
    tables = [profile.tables[n] for n in final]
    top = ranked[0][1] + 0.3 * (ranked[1][1] if len(ranked) > 1 else 0) if ranked else 0.0
    sel = Selection(source_id=profile.source_id, tables=tables, scores={n: scores.get(n, 0) for n in final}, score=top)
    qst = {stem(w) for w in _q_tokens(question)}
    sel.name_hit = any(name_tokens(t.name.split(".")[-1]) & qst for t in tables[:len(chosen)])
    sel.value_hit = any(l.source == profile.source_id for h in hits for l in h.locations)
    sel.schema_text = render_schema(profile, tables, question, hits)
    return sel


def render_schema(profile: Profile, tables: list, question: str, hits: list) -> str:
    qwords = _q_tokens(question)
    qstems = {stem(w) for w in qwords}
    sel_names = {t.name for t in tables}
    lines = []
    for t in tables:
        cols = list(t.columns)
        if len(cols) > 18:
            keep = []
            for c in cols:
                fk = any(c.name in f.cols for f in t.fks)
                if c.is_pk or fk or c.kind == "datetime" or _col_score(c, qstems, qwords) > 0:
                    keep.append(c)
            for c in cols:
                if len(keep) >= 14:
                    break
                if c not in keep and c.kind in ("numeric", "text") and not c.id_like:
                    keep.append(c)
            cols = [c for c in cols if c in keep]
        parts = []
        for c in cols:
            d = f"{c.name} {c.kind if c.kind != 'other' else c.type}"
            if c.is_pk:
                d += " PK"
            if re.search(r"unique_?id$", c.name, re.I):
                d += " [stable real-world id: use this to count or rank people/entities]"
            for f in t.fks:
                if c.name in f.cols and f.ref_table in sel_names:
                    d += f" FK->{f.ref_table}.{f.ref_cols[f.cols.index(c.name)]}"
            if c.domain:
                d += " {" + ", ".join(repr(str(v))[:30] for v in c.domain[:12]) + "}"
            elif c.kind == "datetime" and c.min is not None:
                d += f" [{str(c.min)[:10]}..{str(c.max)[:10]}]"
                if c.text_dates:
                    d += " stored as text"
            elif c.kind == "numeric" and c.min is not None:
                d += f" [{c.min}..{c.max}]"
            elif c.kind == "text" and c.samples and not c.id_like and not c.pii:
                d += " e.g. " + ", ".join(repr(str(v))[:24] for v in c.samples[:3])
            parts.append(d)
        rows = f" (~{t.row_count:,} rows)" if t.row_count is not None else ""
        lines.append(f"TABLE {t.ref}{rows}\n  " + ",\n  ".join(parts))
    return "\n".join(lines)


def route(profiles: dict, question: str, hits: list) -> list:
    """Rank connected sources for a question. profiles: {source_id: Profile}. Returns [(source_id, Selection)] best first."""
    out = []
    for sid, p in profiles.items():
        if not p.tables:
            continue
        sel = select(p, question, hits)
        out.append((sid, sel))
    out.sort(key=lambda x: -x[1].score)
    return out


def ambiguous_sources(ranked: list, margin: float = 0.25) -> list:
    """Sources the question could be about: the same table name is spoken for several of them and no stored value tells them apart,
    or their scores are close."""
    if len(ranked) < 2 or ranked[0][1].score <= 0:
        return []
    by_value = [sid for sid, s in ranked if s.value_hit]
    if by_value:
        return by_value if len(by_value) > 1 else []
    named = [sid for sid, s in ranked if s.name_hit and s.score >= 6]
    if len(named) > 1:
        return named
    best = ranked[0][1].score
    close = [sid for sid, s in ranked if s.score >= best * (1 - margin) and s.score >= 6]
    return close if len(close) > 1 else []
