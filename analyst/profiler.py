"""
Schema understanding. Given ONLY a connection, build a profile of the database:
tables, columns, types, row counts, sample values, value ranges, primary/foreign keys (declared or inferred),
the values of every text column (for domain-word correction) and a reference date for relative dates.

Nothing in here is specific to one database: it works from reflection plus a few cheap queries.
"""
import hashlib
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from sqlalchemy import inspect

from .sources import Source, QueryError

SYSTEM_SCHEMAS = {"information_schema", "pg_catalog", "pg_toast", "sys", "mysql", "performance_schema", "temp", "main_temp"}
SECRET_RE = re.compile(r"(pass(word|wd)?($|_)|^pwd|secret|token|api[_-]?key|credential|\bssn\b|social[_-]?security|card[_-]?(number|no|num)\b|cc[_-]?num|cvv|cvc|\biban\b|account[_-]?number|private[_-]?key|(^|_)salt($|_)|password_?hash)", re.I)
PII_RE = re.compile(r"(e[_-]?mail|phone|mobile|(^|_)fax|address|street|birth|(^|_)dob($|_)|passport|ip[_-]?addr)", re.I)
HEX_ID = re.compile(r"^[0-9a-fA-F-]{16,}$")
ISO_DT = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?(\.\d+)?)?$")
NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")
NOT_ANCHOR = re.compile(r"(estimat|due|expire|limit|deadline|birth|dob|valid_until|end_date|planned|scheduled|forecast|promised)", re.I)
ANCHOR_HINT = re.compile(r"(purchase|order|created|invoice|sale|date|time|placed|booked)", re.I)


@dataclass
class ColumnInfo:
    name: str
    type: str
    kind: str                      # text | numeric | datetime | bool | other
    is_pk: bool = False
    distinct: int | None = None    # exact when not capped
    distinct_capped: bool = False
    samples: list = field(default_factory=list)
    domain: list = field(default_factory=list)   # all values if the column has <= 12 distinct values
    min: object = None
    max: object = None
    text_dates: bool = False       # dates stored as ISO text
    pii: bool = False
    indexed: int = 0               # how many distinct values went into the value index
    id_like: bool = False


@dataclass
class ForeignKey:
    cols: list
    ref_table: str
    ref_cols: list
    inferred: bool = False


@dataclass
class TableInfo:
    name: str                      # key, e.g. "orders" or "sales.orders"
    ref: str                       # exact SQL reference, quoted when needed
    columns: list = field(default_factory=list)
    row_count: int | None = None
    fks: list = field(default_factory=list)
    is_view: bool = False
    pk: list = field(default_factory=list)

    def col(self, name: str):
        for c in self.columns:
            if c.name.lower() == name.lower():
                return c
        return None


@dataclass
class Profile:
    source_id: str
    dialect: str
    tables: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)       # "table.column" -> [[value, count], ...]
    anchor: dict | None = None                       # {"table","column","max","min"}
    partial: bool = False
    skipped_secret: list = field(default_factory=list)
    elapsed_s: float = 0.0

    # ---- (de)serialisation for the on-disk cache ----------------------------------------------------------
    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        tables = {}
        for name, t in d["tables"].items():
            cols = [ColumnInfo(**c) for c in t["columns"]]
            fks = [ForeignKey(**f) for f in t["fks"]]
            tables[name] = TableInfo(name=t["name"], ref=t["ref"], columns=cols, row_count=t["row_count"], fks=fks, is_view=t["is_view"], pk=t.get("pk", []))
        return cls(source_id=d["source_id"], dialect=d["dialect"], tables=tables, values=d["values"], anchor=d["anchor"],
                   partial=d["partial"], skipped_secret=d.get("skipped_secret", []), elapsed_s=d["elapsed_s"])

    def summary(self):
        return {"tables": [{"name": t.name, "rows": t.row_count, "columns": len(t.columns)} for t in self.tables.values()],
                "partial": self.partial, "anchor": self.anchor, "elapsed_s": round(self.elapsed_s, 1),
                "value_count": sum(len(v) for v in self.values.values())}


def _kind(type_str: str) -> str:
    t = type_str.upper()
    if any(k in t for k in ("BOOL",)):
        return "bool"
    if any(k in t for k in ("INT", "NUM", "DEC", "FLOAT", "DOUBLE", "REAL", "MONEY", "SERIAL")):
        return "numeric"
    if any(k in t for k in ("DATE", "TIME")):
        return "datetime"
    if any(k in t for k in ("CHAR", "TEXT", "STRING", "CLOB", "UUID", "ENUM", "NAME", "VARCHAR")):
        return "text"
    return "other"


def _cache_path(source: Source, settings) -> Path | None:
    if not source.path:
        return None
    p = Path(source.path)
    try:
        st = p.stat()
    except OSError:
        return None
    key = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}|v3".encode()).hexdigest()[:16]
    return settings.cache_dir / f"profile_{key}.json"


def profile_source(source: Source, settings, progress=None, use_cache: bool = True) -> Profile:
    cache = _cache_path(source, settings) if use_cache else None
    if cache and cache.exists():
        try:
            prof = Profile.from_dict(json.loads(cache.read_text(encoding="utf-8")))
            prof.source_id = source.id
            return prof
        except Exception:
            pass
    prof = _build(source, settings, progress)
    if cache and not prof.partial:
        try:
            cache.write_text(json.dumps(prof.to_dict()), encoding="utf-8")
        except OSError:
            pass
    return prof


def _build(source: Source, settings, progress) -> Profile:
    t0 = time.perf_counter()
    deadline = t0 + settings.profile_budget_s
    prof = Profile(source_id=source.id, dialect=source.dialect)
    prep = source.engine.dialect.identifier_preparer
    if source.dialect == "duckdb":
        # SQLAlchemy's reflection goes through pg_catalog emulation, which breaks on newer versions: ask DuckDB directly.
        _reflect_duckdb(source, prof, prep)
        insp, default_schema, schemas, todo = None, "main", [None], []
    else:
        insp = inspect(source.engine)
        default_schema = insp.default_schema_name

    schemas = [None]
    if source.dialect == "duckdb":
        pass
    elif source.dialect in ("postgresql", "mysql", "mariadb"):
        try:
            names = [s for s in insp.get_schema_names() if s.lower() not in SYSTEM_SCHEMAS and not s.startswith("pg_")]
            if source.dialect == "postgresql":
                schemas = [s for s in names] or [None]
            else:
                schemas = [default_schema] if default_schema else [None]
        except Exception:
            schemas = [None]

    todo = []
    for sch in ([] if insp is None else schemas):
        qualified = sch not in (None, default_schema, "public", "main")
        try:
            tabs = [(n, False) for n in insp.get_table_names(schema=sch)]
            tabs += [(n, True) for n in insp.get_view_names(schema=sch)]
        except Exception:
            continue
        for n, is_view in tabs:
            if n.startswith("sqlite_") or n.startswith("duckdb_") or n.startswith("pg_"):
                continue
            key = f"{sch}.{n}" if qualified else n
            ref = f"{prep.quote(sch)}.{prep.quote(n)}" if qualified else prep.quote(n)
            todo.append((sch, n, key, ref, is_view))

    for i, (sch, n, key, ref, is_view) in enumerate(todo):
        if progress:
            progress(i, len(todo), key)
        tinfo = TableInfo(name=key, ref=ref, is_view=is_view)
        try:
            pk = set(insp.get_pk_constraint(n, schema=sch).get("constrained_columns") or [])
            tinfo.pk = sorted(pk)
            col_defs = insp.get_columns(n, schema=sch)
        except Exception:
            continue
        for c in col_defs:
            if SECRET_RE.search(c["name"]):
                prof.skipped_secret.append(f"{key}.{c['name']}")
                continue
            ctype = str(c["type"])
            ci = ColumnInfo(name=c["name"], type=ctype, kind=_kind(ctype), is_pk=c["name"] in pk)
            ci.pii = bool(PII_RE.search(c["name"]))
            tinfo.columns.append(ci)
        try:
            for fk in insp.get_foreign_keys(n, schema=sch):
                ref_sch = fk.get("referred_schema")
                ref_key = f"{ref_sch}.{fk['referred_table']}" if ref_sch and ref_sch in schemas and ref_sch not in (default_schema, "public", "main") else fk["referred_table"]
                tinfo.fks.append(ForeignKey(cols=list(fk["constrained_columns"]), ref_table=ref_key, ref_cols=list(fk["referred_columns"])))
        except Exception:
            pass
        prof.tables[key] = tinfo

    for i, tinfo in enumerate(prof.tables.values()):
        if progress:
            progress(i, len(prof.tables), tinfo.name)
        if time.perf_counter() > deadline:
            prof.partial = True
            break
        _profile_table(source, tinfo, prof, settings, deadline)

    _infer_relationships(source, prof)
    _pick_anchor(prof)
    prof.elapsed_s = time.perf_counter() - t0
    return prof


def _reflect_duckdb(source: Source, prof: Profile, prep):
    _c, rows, _t, _ms = source.run(
        "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main' ORDER BY table_name", 10000, 30)
    for name, ttype in rows:
        if name.startswith(("duckdb_", "sqlite_")):
            continue
        t = TableInfo(name=name, ref=prep.quote(name), is_view=str(ttype).upper() != "BASE TABLE")
        _c, cols, _t, _ms = source.run(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = 'main' AND table_name = '%s' ORDER BY ordinal_position"
            % name.replace("'", "''"), 10000, 30)
        try:
            _c, cons, _t, _ms = source.run(
                "SELECT constraint_type, constraint_column_names, referenced_table, referenced_column_names FROM duckdb_constraints() "
                "WHERE schema_name = 'main' AND table_name = '%s'" % name.replace("'", "''"), 1000, 30)
        except Exception:
            cons = []
        pk = set()
        for ctype, ccols, rtab, rcols in cons:
            if ctype == "PRIMARY KEY":
                pk |= set(ccols or [])
            elif ctype == "FOREIGN KEY" and rtab:
                t.fks.append(ForeignKey(cols=list(ccols), ref_table=rtab, ref_cols=list(rcols or [])))
        t.pk = sorted(pk)
        for cname, dtype in cols:
            if SECRET_RE.search(cname):
                prof.skipped_secret.append(f"{name}.{cname}")
                continue
            ci = ColumnInfo(name=cname, type=str(dtype), kind=_kind(str(dtype)), is_pk=cname in pk)
            ci.pii = bool(PII_RE.search(cname))
            t.columns.append(ci)
        prof.tables[name] = t


def _q(source: Source, ident: str) -> str:
    return source.engine.dialect.identifier_preparer.quote(ident)


def _profile_table(source: Source, t: TableInfo, prof: Profile, settings, deadline: float):
    if t.is_view:
        return        # views repeat base-table values; profile the tables only (fast, no duplicate vocab)
    try:
        t.row_count = int(source.scalar(f"SELECT COUNT(*) FROM {t.ref}", timeout_s=6))
    except Exception:
        t.row_count = None

    for c in t.columns:
        if time.perf_counter() > deadline:
            prof.partial = True
            return
        qc = _q(source, c.name)
        if c.pii:
            continue
        # a cheap probe: a handful of distinct values (stops early, so it is fast even on huge tables)
        try:
            _, rows, _, _ = source.run(f"SELECT DISTINCT {qc} FROM {t.ref} WHERE {qc} IS NOT NULL LIMIT 14", max_rows=14, timeout_s=8)
        except QueryError:
            continue
        vals = [r[0] for r in rows]
        if c.kind in ("numeric", "bool", "other"):
            c.samples = [str(v) for v in vals[:5]]
            if len(vals) < 14 and c.kind == "numeric":
                c.domain = sorted(vals)
            continue
        strs = [str(v) for v in vals]
        c.samples = strs[:5]
        if c.kind == "text" and strs and all(ISO_DT.match(v) for v in strs):
            c.kind, c.text_dates = "datetime", True
            continue
        if c.kind == "text" and strs and all(NUM_RE.match(v) for v in strs) and c.name.lower().endswith(("_cm", "_g", "_qty", "price", "value", "amount", "total")):
            c.kind = "numeric"
            continue
        if c.kind == "datetime":
            continue
        if strs and (all(HEX_ID.match(v) for v in strs) or (c.is_pk and not any(" " in v for v in strs))):
            c.id_like = True
            continue
        if c.kind == "text" and strs and sum(len(v) for v in strs) / len(strs) > 60:
            continue   # free text, not a vocabulary
        if c.kind not in ("text", "other"):
            continue
        # full value list (with counts) for domain-word correction
        cap = settings.value_index_max_per_column
        try:
            _, rows, _, _ = source.run(
                f"SELECT {qc}, COUNT(*) AS n FROM {t.ref} WHERE {qc} IS NOT NULL GROUP BY {qc} ORDER BY n DESC LIMIT {cap + 1}",
                max_rows=cap + 1, timeout_s=12)
        except QueryError:
            continue
        c.distinct_capped = len(rows) > cap
        rows = rows[:cap]
        c.distinct = len(rows)
        if rows and all(HEX_ID.match(str(r[0])) for r in rows[:50]):
            c.id_like = True
            continue
        if rows:
            c.samples = [str(r[0]) for r in rows[:5]]
            if len(rows) <= 12:
                c.domain = [str(r[0]) for r in rows]
            if t.row_count and not c.distinct_capped and c.distinct >= 0.95 * t.row_count and t.row_count > 200 \
                    and re.search(r"(^|_)(id|uuid|key|code|ref|number|no)$", c.name, re.I):
                c.id_like = True       # unique identifier-like column: not a vocabulary
                continue
            c.indexed = len(rows)
            prof.values[f"{t.name}.{c.name}"] = [[str(r[0]), int(r[1])] for r in rows]

    # min / max of numeric and datetime columns in one pass
    mm = [c for c in t.columns if c.kind in ("numeric", "datetime") and not c.pii]
    if mm and time.perf_counter() < deadline:
        sel = ", ".join(f"MIN({_q(source, c.name)}), MAX({_q(source, c.name)})" for c in mm)
        try:
            _, rows, _, _ = source.run(f"SELECT {sel} FROM {t.ref}", max_rows=1, timeout_s=10)
            for i, c in enumerate(mm):
                c.min, c.max = rows[0][2 * i], rows[0][2 * i + 1]
        except QueryError:
            pass


def _stem(col: str) -> str:
    c = re.sub(r"(_id|_key|_code|_no|id)$", "", col.lower())
    return c.strip("_ ")


GENERIC_TABLE_WORDS = {"dataset", "data", "table", "tbl", "tb", "dim", "fact", "view", "raw", "stg", "csv", "export", "tab"}


def _tokens(name: str) -> list:
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]


def _name_score(table: str, col: str) -> int:
    """2 = the table is named after the key (order_id <-> orders, ArtistId <-> Artist, order_id <-> olist_orders_dataset);
    1 = starts with it (product_category_name <-> product_category_name_translation); 0 = unrelated."""
    toks = [w for w in _tokens(table) if w not in GENERIC_TABLE_WORDS] or _tokens(table)
    ctoks = _tokens(_stem(col))
    if not ctoks:
        return 0
    sing = lambda w: w[:-1] if w.endswith("s") and len(w) > 3 else w          # noqa: E731
    t_s, c_s = [sing(w) for w in toks], [sing(w) for w in ctoks]
    if t_s[-len(c_s):] == c_s:
        return 2
    t = "".join(toks)
    c = "".join(ctoks)
    return 1 if t.startswith(c) or "".join(t_s).startswith("".join(c_s)) else 0


def _name_match(table: str, col: str) -> bool:
    return _name_score(table, col) > 0


def _infer_relationships(source: Source, prof: Profile):
    """Many exported/CSV databases declare no foreign keys. Infer them: same column name, the parent side is a key
    (unique, and the table is named after it), and the child's values really exist in the parent."""
    real = [t for t in prof.tables.values() if not t.is_view and t.row_count]
    declared = {(t.name, f.cols[0]) for t in real for f in t.fks if len(f.cols) == 1}
    by_name: dict[str, list] = {}
    for t in real:
        for c in t.columns:
            by_name.setdefault(c.name.lower(), []).append((t, c))

    uniq_cache: dict = {}

    def unique_in(t: TableInfo, c: ColumnInfo) -> bool:
        k = (t.name, c.name)
        if k in uniq_cache:
            return uniq_cache[k]
        if t.pk == [c.name]:
            ok = True
        elif c.is_pk and len(t.pk) > 1:
            ok = False
        else:
            qc = _q(source, c.name)
            try:
                if (t.row_count or 0) <= 200_000:
                    n = source.scalar(f"SELECT COUNT(DISTINCT {qc}) FROM {t.ref}", timeout_s=8)
                    ok = n is not None and n >= 0.98 * t.row_count
                else:   # big table: a duplicate inside a 20k-row sample proves it is not a key
                    _, rows, _, _ = source.run(f"SELECT {qc} FROM {t.ref} LIMIT 20000", max_rows=20000, timeout_s=8)
                    vals = [r[0] for r in rows]
                    ok = len(set(vals)) == len(vals)
            except Exception:
                ok = False
        uniq_cache[k] = ok
        return ok

    for name, occ in by_name.items():
        if len(occ) < 2 or c_is_generic(name):
            continue
        parents = [(t, c) for t, c in occ if unique_in(t, c)]
        best = max((_name_score(t.name, c.name) for t, c in parents), default=0)
        parents = [(t, c) for t, c in parents if _name_score(t.name, c.name) == best] if best else parents[:1]
        for parent_t, parent_c in parents:
            for child_t, child_c in occ:
                if child_t is parent_t or (child_t.name, child_c.name) in declared:
                    continue
                if any(f.ref_table == parent_t.name and child_c.name in f.cols for f in child_t.fks):
                    continue
                if not ({child_c.kind, parent_c.kind} <= {"numeric", "text", "other"} or child_c.kind == parent_c.kind):
                    continue
                if _name_score(child_t.name, child_c.name) == 2 and unique_in(child_t, child_c) and _name_score(parent_t.name, parent_c.name) < 2:
                    continue    # the child is itself the entity this key names; the relation points the other way
                if _values_overlap(source, child_t, child_c, parent_t, parent_c):
                    child_t.fks.append(ForeignKey(cols=[child_c.name], ref_table=parent_t.name, ref_cols=[parent_c.name], inferred=True))


def c_is_generic(name: str) -> bool:
    return name in ("id", "name", "date", "created_at", "updated_at", "description", "type", "status", "notes")


def _values_overlap(source, ct, cc, pt, pc) -> bool:
    try:
        _, rows, _, _ = source.run(f"SELECT DISTINCT {_q(source, cc.name)} FROM {ct.ref} WHERE {_q(source, cc.name)} IS NOT NULL LIMIT 60",
                                   max_rows=60, timeout_s=8)
        vals = [r[0] for r in rows]
        if not vals:
            return False
        lits = ", ".join(("'" + str(v).replace("'", "''") + "'") if isinstance(v, str) else str(v) for v in vals)
        n = source.scalar(f"SELECT COUNT(DISTINCT {_q(source, pc.name)}) FROM {pt.ref} WHERE {_q(source, pc.name)} IN ({lits})", timeout_s=8)
        return n is not None and n >= 0.8 * len(vals)
    except Exception:
        return False


def _pick_anchor(prof: Profile):
    """Reference date for relative expressions ('last quarter'): the latest date of the main event column."""
    best = None
    for t in prof.tables.values():
        if t.is_view:
            continue
        for c in t.columns:
            if c.kind != "datetime" or not c.max or NOT_ANCHOR.search(c.name):
                continue
            score = (1 if ANCHOR_HINT.search(c.name) else 0, t.row_count or 0)
            if best is None or score > best[0]:
                best = (score, t, c)
    if best:
        _, t, c = best
        prof.anchor = {"table": t.name, "column": c.name, "min": str(c.min), "max": str(c.max)}
