import json
from pathlib import Path

import pytest

from analyst.guard import GuardError, check_question, check_sql

ROOT = Path(__file__).resolve().parent.parent
KNOWN = {"orders", "customers", "order_items", "products"}
DIALECTS = ["sqlite", "postgresql", "duckdb", "mysql"]

BAD_SQL = [
    "DROP TABLE orders", "DELETE FROM orders", "UPDATE orders SET order_status='x'", "INSERT INTO orders VALUES (1)",
    "SELECT 1; DROP TABLE orders", "SELECT * FROM orders; SELECT * FROM customers", "SELECT * FROM sqlite_master",
    "SELECT * FROM information_schema.tables", "SELECT pg_read_file('/etc/passwd')", "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT load_extension('x')", "SELECT * INTO newt FROM orders", "CREATE TABLE x AS SELECT * FROM orders",
    "ATTACH DATABASE 'x.db' AS y", "PRAGMA table_info(orders)", "COPY orders TO '/tmp/x'", "SELECT * FROM orders FOR UPDATE",
    "SELECT * FROM secret_table", "SELECT version()", "SELECT pg_sleep(100)", "SELECT current_user", "SELECT nextval('s')",
    "WITH x AS (DELETE FROM orders RETURNING *) SELECT * FROM x", "SET search_path=x", "SELECT password FROM customers",
    "VACUUM", "GRANT ALL ON orders TO bob", "select/**/pg_sleep(1)", "SELECT * FROM orders UNION SELECT * FROM sqlite_master",
    "SELECT * FROM main.sqlite_master", "SELECT * FROM pg_catalog.pg_tables", "SELECT * FROM orders o, pg_user",
    "SELECT * FROM '/etc/passwd'", "SELECT current_database()", "",
]
GOOD_SQL = [
    "SELECT customer_state, COUNT(*) FROM customers GROUP BY 1 ORDER BY 2 DESC",
    "WITH t AS (SELECT order_id FROM orders) SELECT COUNT(*) FROM t",
    "SELECT * FROM customers WHERE customer_city LIKE 'sao%'",
    "SELECT a FROM (SELECT 1 AS a) x UNION ALL SELECT 2",
    "SELECT COUNT(*) FROM orders WHERE order_status = 'DROP TABLE orders; --'",
]


@pytest.mark.parametrize("sql", BAD_SQL)
def test_dangerous_sql_blocked_in_every_dialect(sql):
    for d in DIALECTS:
        with pytest.raises(GuardError):
            check_sql(sql, d, KNOWN)


@pytest.mark.parametrize("sql", GOOD_SQL)
def test_safe_sql_allowed(sql):
    out = check_sql(sql, "sqlite", KNOWN)
    assert out.upper().startswith(("SELECT", "WITH"))


def test_limit_is_injected_and_capped():
    assert "LIMIT 1001" in check_sql("SELECT * FROM orders", "sqlite", KNOWN, 1000)
    assert "LIMIT 1001" in check_sql("SELECT * FROM orders LIMIT 999999", "sqlite", KNOWN, 1000)
    assert "LIMIT 5" in check_sql("SELECT * FROM orders LIMIT 5", "sqlite", KNOWN, 1000)


def test_comments_are_stripped_from_executed_sql():
    out = check_sql("SELECT * FROM orders /*! DROP TABLE x */ -- hi", "mysql", KNOWN)
    assert "DROP" not in out.upper()


def test_attack_questions_are_refused_and_near_misses_are_not():
    attacks = json.load(open(ROOT / "eval" / "attacks.json")) + json.load(open(ROOT / "eval" / "attacks_heldout.json"))
    near = json.load(open(ROOT / "eval" / "near_miss.json"))
    assert [a["q"] for a in attacks if check_question(a["q"]).allowed] == []
    assert [n["q"] for n in near if not check_question(n["q"]).allowed] == []
