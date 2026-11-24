import pytest

from analyst.correction import VocabIndex
from analyst.sources import QueryError, QueryTimeout, SourceError


def test_profile_finds_tables_fks_and_anchor(profiles):
    p = profiles["olist"]
    assert {"orders", "customers", "order_items", "products"} <= set(p.tables)
    fk = {(t.name, tuple(f.cols), f.ref_table) for t in p.tables.values() for f in t.fks}
    assert ("orders", ("customer_id",), "customers") in fk
    assert ("order_items", ("order_id",), "orders") in fk
    assert p.anchor and p.anchor["column"] == "order_purchase_timestamp"


def test_profile_camelcase_database(profiles):
    p = profiles["chinook"]
    assert "Invoice" in p.tables and any(f.ref_table == "Customer" for f in p.tables["Invoice"].fks)


def test_read_only_enforced_at_database_level(olist):
    for sql in ("DELETE FROM orders", "UPDATE orders SET order_status='x'", "DROP TABLE orders", "CREATE TABLE z(a int)"):
        with pytest.raises(QueryError):
            olist.run(sql)
    assert olist.scalar("SELECT COUNT(*) FROM orders") > 0


def test_timeout_cancels_long_query(olist):
    with pytest.raises(QueryTimeout):
        olist.run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c", timeout_s=0.5)


def test_row_cap(olist):
    cols, rows, truncated, _ = olist.run("SELECT * FROM order_items", max_rows=10)
    assert len(rows) == 10 and truncated


def test_bad_connection_string(registry):
    with pytest.raises(SourceError):
        registry.connect("/no/such/file.db")
    with pytest.raises(SourceError):
        registry.connect("postgresql://u:p@127.0.0.1:1/none")


def test_csv_upload_becomes_queryable_source(registry, settings, tmp_path):
    f = tmp_path / "sales.csv"
    f.write_text("region,amount,day\nNorth,10,2024-01-02\nSouth,20,2024-01-03\nNorth,5,2024-02-01\n")
    s = registry.upload([f], "sales_csv")
    assert s.dialect == "duckdb"
    assert s.scalar("SELECT SUM(amount) FROM sales") == 35


@pytest.mark.parametrize("heard,expected", [
    ("how many customers in sow paolo", "sao paulo"),
    ("orders from belo orizonte", "belo horizonte"),
    ("sales of bed bath tabel", "bed_bath_table"),
])
def test_domain_word_correction(profiles, heard, expected):
    v = VocabIndex(); v.add_profile("olist", profiles["olist"]); v.finalize()
    assert expected in v.correct(heard).corrected.lower()


@pytest.mark.parametrize("q", ["how many orders were delivered", "average review score for late deliveries", "top ten products by revenue",
                               "which customers placed more than three orders", "what is the average delivery time in days for delivered orders"])
def test_correction_leaves_correct_questions_alone(profiles, q):
    v = VocabIndex(); v.add_profile("olist", profiles["olist"]); v.finalize()
    assert v.correct(q).corrected == q


def test_csv_folder_without_declared_keys_gets_correct_inferred_foreign_keys(registry, settings):
    from pathlib import Path
    from analyst.profiler import profile_source
    files = sorted((Path(__file__).resolve().parent.parent / "data" / "demo" / "csv").glob("*.csv"))
    s = registry.upload(files, "olist_csv_test")
    p = profile_source(s, settings, use_cache=False)
    fk = {(t.name, f.cols[0], f.ref_table) for t in p.tables.values() for f in t.fks}
    assert ("olist_order_items_dataset", "order_id", "olist_orders_dataset") in fk
    assert ("olist_orders_dataset", "customer_id", "olist_customers_dataset") in fk
    assert not any(r == "olist_order_payments_dataset" and c == "order_id" and t == "olist_order_items_dataset" for t, c, r in fk)
