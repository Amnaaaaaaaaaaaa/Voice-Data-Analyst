"""
Data sources. A source is anything reachable by a connection string or a file:
SQLite / DuckDB / PostgreSQL / MySQL (via SQLAlchemy) or CSV / Parquet / JSON files (loaded into DuckDB).

Every engine is opened READ-ONLY at the database level, with a statement timeout and a row cap, so even
if the SQL guard had a bug the data could not be changed.
"""
import datetime as dt
import decimal
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import duckdb
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine, make_url

SQLITE_EXT = {".db", ".sqlite", ".sqlite3", ".db3"}
DUCKDB_EXT = {".duckdb", ".ddb"}
TABLE_EXT = {".csv", ".tsv", ".parquet", ".json", ".jsonl", ".ndjson"}


class SourceError(Exception):
    pass


class QueryError(Exception):
    """The database rejected or failed the query (message is safe to show / feed to self-repair)."""


class QueryTimeout(QueryError):
    pass


def slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return s or "source"


def _jsonable(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat(sep=" ") if isinstance(v, dt.datetime) else v.isoformat()
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<{len(bytes(v))} bytes>"
    return str(v)


@dataclass
class Source:
    id: str
    name: str
    dialect: str          # sqlite | duckdb | postgresql | mysql | ...
    display: str          # connection string with the password hidden
    engine: Engine
    kind: str             # file | url | upload
    path: str | None = None
    profile: object = None   # filled in by profiler.profile_source
    profiling: str = "pending"   # pending | running | ready | failed

    # -- execution -------------------------------------------------------------------------------
    def run(self, sql: str, max_rows: int = 1000, timeout_s: float = 15.0):
        """Run one read-only statement. Returns (columns, rows, truncated, elapsed_ms)."""
        t0 = time.perf_counter()
        conn = self.engine.connect()
        raw = conn.connection.driver_connection
        fired = threading.Event()

        def cancel():
            fired.set()
            try:
                if self.dialect in ("sqlite", "duckdb"):
                    raw.interrupt()
                elif self.dialect == "postgresql":
                    raw.cancel()
            except Exception:
                pass

        timer = threading.Timer(timeout_s, cancel)
        timer.start()
        cur = None
        try:
            # Raw DBAPI cursor with NO parameters: nothing in the SQL text (%, :name) is treated as a placeholder.
            cur = raw.cursor()
            cur.execute(sql)
            if cur.description is None:
                raise QueryError("The statement did not return rows.")
            cols = [str(d[0]) for d in cur.description]
            rows = cur.fetchmany(max_rows + 1)
        except QueryError:
            raise
        except Exception as e:  # noqa: BLE001 - normalise driver errors
            if fired.is_set():
                raise QueryTimeout(f"Query exceeded {timeout_s:g}s and was cancelled.") from e
            msg = str(e).strip().splitlines()[0] if str(e).strip() else repr(e)
            raise QueryError(msg[:400]) from e
        finally:
            timer.cancel()
            try:
                if cur is not None:
                    cur.close()
            except Exception:
                pass
            try:
                conn.rollback()
            except Exception:
                pass
            conn.close()
        truncated = len(rows) > max_rows
        rows = [tuple(_jsonable(v) for v in r) for r in rows[:max_rows]]
        return cols, rows, truncated, (time.perf_counter() - t0) * 1000

    def scalar(self, sql: str, timeout_s: float = 10.0):
        cols, rows, _, _ = self.run(sql, max_rows=1, timeout_s=timeout_s)
        return rows[0][0] if rows else None


# ---- engine construction ---------------------------------------------------------------------------
def _sqlite_engine(path: Path) -> Engine:
    uri = f"{path.resolve().as_uri()}?mode=ro"
    eng = create_engine("sqlite://", creator=lambda: sqlite3.connect(uri, uri=True, check_same_thread=False))

    @event.listens_for(eng, "connect")
    def _ro(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA query_only = ON")
        dbapi_conn.execute("PRAGMA temp_store = MEMORY")        # temp B-trees in RAM, not on a slow disk
        dbapi_conn.execute("PRAGMA cache_size = -262144")       # 256 MB page cache
        dbapi_conn.execute("PRAGMA mmap_size = 268435456")
    return eng


def _duckdb_engine(path: Path) -> Engine:
    return create_engine(f"duckdb:///{path.resolve().as_posix()}",
                         connect_args={"read_only": True, "config": {"enable_external_access": False}})


def _normalise_url(spec: str) -> str:
    spec = spec.strip().strip('"').strip("'")
    for old, new in (("postgres://", "postgresql+psycopg://"), ("postgresql://", "postgresql+psycopg://"),
                     ("mysql://", "mysql+pymysql://")):
        if spec.startswith(old):
            return new + spec[len(old):]
    return spec


def _url_engine(spec: str, query_timeout_s: float) -> tuple[Engine, str]:
    url = make_url(_normalise_url(spec))
    backend = url.get_backend_name()
    if backend == "sqlite":
        if not url.database or url.database == ":memory:":
            raise SourceError("In-memory SQLite has no data to analyse. Give a file path.")
        return _sqlite_engine(Path(url.database)), "sqlite"
    if backend == "duckdb":
        if not url.database or url.database == ":memory:":
            raise SourceError("In-memory DuckDB has no data to analyse. Give a file path.")
        return _duckdb_engine(Path(url.database)), "duckdb"
    if backend == "postgresql":
        opts = f"-c default_transaction_read_only=on -c statement_timeout={int(query_timeout_s * 1000)}"
        return create_engine(url, connect_args={"options": opts}, pool_pre_ping=True), "postgresql"
    eng = create_engine(url, pool_pre_ping=True)
    if backend in ("mysql", "mariadb"):
        @event.listens_for(eng, "connect")
        def _ro(dbapi_conn, _rec):
            cur = dbapi_conn.cursor()
            cur.execute("SET SESSION TRANSACTION READ ONLY")
            cur.close()
    return eng, backend


def import_files(paths: list[Path], dest: Path) -> Path:
    """CSV / TSV / Parquet / JSON files -> one DuckDB file, one table per file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    con = duckdb.connect(str(dest))
    used = set()
    try:
        for p in paths:
            p = Path(p)
            base = slug(p.stem) or "table"
            name, n = base, 2
            while name in used:
                name, n = f"{base}_{n}", n + 1
            used.add(name)
            ext = p.suffix.lower()
            lit = str(p).replace("'", "''")
            if ext in (".csv", ".tsv"):
                reader = f"read_csv_auto('{lit}', sample_size=-1, ignore_errors=true)"
            elif ext == ".parquet":
                reader = f"read_parquet('{lit}')"
            else:
                reader = f"read_json_auto('{lit}')"
            try:
                con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM {reader}')
            except Exception as e:  # noqa: BLE001
                raise SourceError(f"Could not read {p.name}: {e}") from e
    finally:
        con.close()
    return dest


class Registry:
    def __init__(self, settings):
        self.settings = settings
        self.sources: dict[str, Source] = {}
        self._lock = threading.Lock()

    def _unique_id(self, base: str) -> str:
        sid, n = base, 2
        while sid in self.sources:
            sid, n = f"{base}_{n}", n + 1
        return sid

    def connect(self, spec: str, name: str | None = None) -> Source:
        """Connect to a connection string OR a local file path (db / duckdb / csv / parquet / json)."""
        spec = spec.strip().strip('"').strip("'")
        if not spec:
            raise SourceError("Empty connection string.")
        p = Path(spec).expanduser()
        try:
            if "://" not in spec and p.exists():
                ext = p.suffix.lower()
                if ext in SQLITE_EXT:
                    engine, dialect, kind = _sqlite_engine(p), "sqlite", "file"
                elif ext in DUCKDB_EXT:
                    engine, dialect, kind = _duckdb_engine(p), "duckdb", "file"
                elif ext in TABLE_EXT:
                    return self.upload([p], name or p.stem)
                else:
                    raise SourceError(f"Unsupported file type '{ext}'. Use .db/.sqlite, .duckdb, .csv, .parquet or .json.")
                display, path = str(p), str(p)
            elif "://" in spec:
                engine, dialect = _url_engine(spec, self.settings.query_timeout_s)
                kind, path = "url", None
                display = make_url(_normalise_url(spec)).render_as_string(hide_password=True)
            else:
                raise SourceError(f"'{spec}' is not an existing file or a connection string.")
            # fail fast on bad credentials / unreachable host
            with engine.connect() as c:
                c.exec_driver_sql("SELECT 1")
        except SourceError:
            raise
        except Exception as e:  # noqa: BLE001
            msg = str(getattr(e, "orig", e)).strip().splitlines()[0]
            raise SourceError(f"Could not connect: {msg[:300]}") from e
        return self._add(Source(id="", name=name or (p.stem if kind == "file" else dialect), dialect=dialect,
                                display=display, engine=engine, kind=kind, path=path))

    def upload(self, paths: list[Path], name: str) -> Source:
        dest = self.settings.upload_dir / f"{slug(name)}.duckdb"
        import_files([Path(p) for p in paths], dest)
        engine = _duckdb_engine(dest)
        with engine.connect() as c:
            c.exec_driver_sql("SELECT 1")
        return self._add(Source(id="", name=name, dialect="duckdb", display=str(dest), engine=engine,
                                kind="upload", path=str(dest)))

    def _add(self, src: Source) -> Source:
        with self._lock:
            src.id = self._unique_id(slug(src.name))
            self.sources[src.id] = src
        return src

    def get(self, sid: str) -> Source:
        return self.sources[sid]

    def remove(self, sid: str):
        with self._lock:
            src = self.sources.pop(sid, None)
        if src:
            src.engine.dispose()

    def all(self) -> list[Source]:
        return list(self.sources.values())
