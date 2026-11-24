"""
Copy every table of a SQLite file into another database (PostgreSQL, DuckDB, ...), keeping the data typed.
Useful to try the second data engine:

    python scripts/copy_to_db.py data/olist.sqlite postgresql://user:pass@localhost:5432/olist
    python scripts/copy_to_db.py data/olist.sqlite duckdb:///data/olist.duckdb

Columns that hold ISO timestamps as text in the SQLite file become real TIMESTAMP columns in the target.
"""
import re
import sqlite3
import sys

from sqlalchemy import Column, Float, Integer, MetaData, Table, Text, DateTime, create_engine
from datetime import datetime

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?$")


def copy(src_path: str, target_url: str):
    if target_url.startswith(("postgres://", "postgresql://")):
        target_url = target_url.replace("://", "+psycopg://", 1)
    src = sqlite3.connect(src_path)
    eng = create_engine(target_url)
    meta = MetaData()
    plan = []
    for (name,) in src.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        cols = src.execute(f'PRAGMA table_info("{name}")').fetchall()
        sample = src.execute(f'SELECT * FROM "{name}" LIMIT 50').fetchall()
        sa_cols, conv = [], []
        for i, (_cid, cname, ctype, *_rest) in enumerate(cols):
            vals = [r[i] for r in sample if r[i] is not None]
            t = (ctype or "").upper()
            if vals and all(isinstance(v, str) and ISO.match(v) for v in vals):
                sa_cols.append(Column(cname, DateTime)); conv.append("dt")
            elif "INT" in t:
                sa_cols.append(Column(cname, Integer)); conv.append(None)
            elif any(k in t for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")):
                sa_cols.append(Column(cname, Float)); conv.append(None)
            else:
                sa_cols.append(Column(cname, Text)); conv.append(None)
        tbl = Table(name, meta, *sa_cols)
        plan.append((name, tbl, conv, [c[1] for c in cols]))
    meta.drop_all(eng)
    meta.create_all(eng)
    with eng.begin() as conn:
        for name, tbl, conv, cnames in plan:
            rows = src.execute(f'SELECT * FROM "{name}"').fetchall()
            batch = []
            for r in rows:
                d = {}
                for c, v, k in zip(cnames, r, conv):
                    if v is not None and k == "dt":
                        v = datetime.fromisoformat(v)
                    d[c] = v
                batch.append(d)
                if len(batch) >= 5000:
                    conn.execute(tbl.insert(), batch); batch = []
            if batch:
                conn.execute(tbl.insert(), batch)
            print(f"  {name}: {len(rows)} rows")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    copy(sys.argv[1], sys.argv[2])
