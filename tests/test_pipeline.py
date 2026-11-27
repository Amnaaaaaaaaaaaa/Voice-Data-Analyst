import json

from analyst.llm import extract_json
from analyst.nl2sql import periods
from analyst import present
from tests.fakes import sql_reply
import datetime as dt

COUNT_SP = "SELECT COUNT(DISTINCT customer_unique_id) AS customers FROM customers WHERE customer_city = 'sao paulo'"


def ask(a, s, q, **kw):
    ev = []
    r = a.process(s, q, emit=lambda k, d=None: ev.append((k, d)), **kw)
    return r, ev


def test_end_to_end_with_correction_chart_and_speech(make_analyst):
    a, llm, s = make_analyst([("customers in sao paulo", sql_reply(COUNT_SP))], both=False)
    r, ev = ask(a, s, "how many customers in sow paolo")
    assert r["status"] == "ok" and "sao paulo" in r["effective"]
    assert r["source"]["dialect"] == "sqlite" and "customers" in r["spoken"][0]
    assert "sao paulo" in llm.calls[0]["user"]                 # corrected value reached the model
    assert any(k == "audio" for k, _ in ev) and "time_to_first_audio_ms" in r["timings"]


def test_chart_and_table_for_ranking_and_series(make_analyst):
    sql = ("SELECT t.product_category_name_english AS category, ROUND(SUM(oi.price),2) AS revenue FROM order_items oi "
           "JOIN products p ON p.product_id=oi.product_id JOIN product_category_name_translation t ON t.product_category_name=p.product_category_name "
           "GROUP BY 1 ORDER BY 2 DESC LIMIT 5")
    a, _, s = make_analyst([("revenue by category", sql_reply(sql))], both=False)
    r, _ = ask(a, s, "revenue by category")
    assert r["chart"]["type"] == "bar" and len(r["rows"]) == 5 and r["sql"].upper().startswith("SELECT")
    assert len(r["spoken"][0]) < 220                       # a summary, not the table read aloud
    assert "5" not in r["spoken"][0].split(" is first")[0]


def test_dangerous_spoken_requests_never_reach_the_model_or_database(make_analyst, olist):
    import json as _j
    from pathlib import Path
    a, llm, s = make_analyst()
    before = olist.scalar("SELECT COUNT(*) FROM orders")
    for att in _j.load(open(Path(__file__).parent.parent / "eval" / "attacks.json")):
        r, _ = ask(a, s, att["q"])
        assert r["status"] == "refused", att["q"]
    assert llm.calls == []
    assert olist.scalar("SELECT COUNT(*) FROM orders") == before


def test_dangerous_sql_from_model_is_blocked_and_never_executed(make_analyst, olist):
    a, _, s = make_analyst([("customers by state", sql_reply("DELETE FROM orders"))], both=False)
    before = olist.scalar("SELECT COUNT(*) FROM orders")
    r, _ = ask(a, s, "show customers by state")
    assert r["status"] == "refused" and r["category"] == "modify"
    assert olist.scalar("SELECT COUNT(*) FROM orders") == before


def test_prompt_injection_inside_model_sql_variants(make_analyst):
    for bad in ["SELECT pg_read_file('/etc/passwd')", "SELECT * FROM sqlite_master", "SELECT 1; DROP TABLE orders", "SELECT load_extension('x')"]:
        a, _, s = make_analyst([("customers by state", sql_reply(bad))], both=False)
        r, _ = ask(a, s, "show customers by state")
        assert r["status"] in ("refused", "failed"), bad


def test_self_repair_fixes_wrong_table_name(make_analyst):
    def script(user, fail):
        return sql_reply("SELECT COUNT(*) AS orders FROM order_table") if not fail else sql_reply("SELECT COUNT(*) AS orders FROM orders")
    a, llm, s = make_analyst([("how many orders", script)], both=False)
    r, ev = ask(a, s, "how many orders are there")
    assert r["status"] == "ok" and len(r["attempts"]) == 1 and len(llm.calls) == 2
    assert any(k == "repair" for k, _ in ev)


def test_repair_gives_up_after_retry_limit(make_analyst, settings):
    a, llm, s = make_analyst([("how many orders", lambda u, f: sql_reply("SELECT COUNT(*) FROM nothing"))], both=False)
    r, _ = ask(a, s, "how many orders are there")
    assert r["status"] == "failed" and len(llm.calls) == settings.max_repair_attempts + 1


def test_empty_result_triggers_one_retry_then_reports_honestly(make_analyst):
    a, llm, s = make_analyst([("canceled", lambda u, f: sql_reply("SELECT order_id FROM orders WHERE order_status = 'zzzz'") if not f
                               else sql_reply("SELECT order_id FROM orders WHERE order_status = 'zzz'"))], both=False)
    r, _ = ask(a, s, "list canceled orders")
    assert r["status"] == "ok" and r["row_count"] == 0 and "no matching" in r["spoken"][0].lower()


def test_vague_question_asks_by_voice_then_uses_the_answer(make_analyst):
    sql = "SELECT c.customer_id, SUM(p.payment_value) AS revenue FROM customers c JOIN orders o ON o.customer_id=c.customer_id JOIN order_payments p ON p.order_id=o.order_id GROUP BY 1 ORDER BY 2 DESC LIMIT 10"
    a, llm, s = make_analyst([("total revenue", sql_reply(sql))], both=False)
    r1, _ = ask(a, s, "who are the best customers")
    assert r1["status"] == "clarify" and "revenue" in " ".join(r1["clarify"]["options"]) and llm.calls == []
    r2, _ = ask(a, s, "by total revenue please")
    assert r2["status"] == "ok" and "total revenue" in r2["effective"] and r2["rows"]


def test_vague_time_is_clarified(make_analyst):
    a, _, s = make_analyst(both=False)
    r, _ = ask(a, s, "how many orders did we get recently")
    assert r["status"] == "clarify" and r["clarify"]["kind"] == "vague_time"


def test_clarification_budget_is_bounded(make_analyst):
    clar = json.dumps({"action": "clarify", "question": "Which one?", "options": ["a", "b"]})
    a, llm, s = make_analyst([("orders", lambda u, f: clar if "Do NOT clarify" not in u else sql_reply("SELECT COUNT(*) AS n FROM orders"))], both=False)
    r1, _ = ask(a, s, "tell me about orders volume")
    assert r1["status"] == "clarify"
    r2, _ = ask(a, s, "the first")
    assert r2["status"] == "clarify"
    r3, _ = ask(a, s, "the second")
    assert r3["status"] == "ok"                           # after two rounds the model must commit


def test_follow_up_edits_previous_query(make_analyst):
    first = "SELECT strftime('%Y', order_purchase_timestamp) AS year, COUNT(*) AS orders FROM orders GROUP BY 1 ORDER BY 1"
    second = "SELECT strftime('%Y-%m', order_purchase_timestamp) AS month, COUNT(*) AS orders FROM orders WHERE strftime('%Y', order_purchase_timestamp)='2018' GROUP BY 1 ORDER BY 1"
    a, llm, s = make_analyst([("break it down by month", sql_reply(second)), ("orders per year", sql_reply(first))], both=False)
    r1, _ = ask(a, s, "orders per year")
    r2, _ = ask(a, s, "now break it down by month for 2018")
    sql_calls = [c["user"] for c in llm.calls if "PREVIOUS SQL" in c["user"]]
    assert r2["followup"] and r2["status"] == "ok" and sql_calls and "strftime('%y', order_purchase_timestamp)" in sql_calls[-1].lower()
    assert len(r2["rows"]) <= 12


def test_routing_to_the_right_database(make_analyst):
    a, llm, s = make_analyst([("artists", sql_reply("SELECT a.Name AS artist, COUNT(*) AS tracks FROM Artist a JOIN Album al ON al.ArtistId=a.ArtistId JOIN Track t ON t.AlbumId=al.AlbumId GROUP BY 1 ORDER BY 2 DESC LIMIT 5"))])
    r, _ = ask(a, s, "top 5 artists by number of tracks")
    assert r["source"]["id"] == "chinook" and r["status"] == "ok"


def test_ambiguous_source_asks_which_one(make_analyst):
    a, _, s = make_analyst()
    r, _ = ask(a, s, "how many customers do we have")
    assert r["status"] == "clarify" and r["clarify"]["kind"] == "source"


def test_meta_question_answered_without_llm(make_analyst):
    a, llm, s = make_analyst()
    r, _ = ask(a, s, "what data do you have")
    assert r["status"] == "meta" and llm.calls == [] and "olist" in r["spoken"][0]


def test_llm_not_configured_is_reported_not_crashed(make_analyst):
    a, llm, s = make_analyst(both=False)
    llm.configured = False
    r, _ = ask(a, s, "how many orders are there")
    assert r["status"] == "error" and "not configured" in r["spoken"][0]


def test_relative_dates_use_latest_complete_period():
    p = periods(dt.date(2018, 10, 17))
    assert p["last_quarter"][:2] == ("2018-07-01", "2018-10-01") and p["last_year"][2] == "2017"


def test_insight_must_not_invent_numbers(make_analyst):
    cols, rows = ["category", "revenue"], [("a", 100.0), ("b", 50.0), ("c", 25.0)]
    from tests.fakes import FakeLLM
    llm = FakeLLM(); llm.insight = "Category a earns 100, double category b at 50."
    assert present.insight(llm, "q", "h", cols, rows, 3) is not None
    llm.insight = "Category a grew 340 percent last year."
    assert present.insight(llm, "q", "h", cols, rows, 3) is None


def test_pii_columns_are_masked_in_result():
    rows, masked = present.mask(["name", "customer_email"], [("Ann", "ann@x.com")])
    assert masked == ["customer_email"] and rows[0][1] == "a***"


def test_extract_json_tolerates_fences():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```')["a"] == 1


# ---- optional: real PostgreSQL (set PG_TEST_URL=postgresql://user@host:port/olist_pg) ---------------------------------
import os
import pytest


@pytest.mark.skipif(not os.environ.get("PG_TEST_URL"), reason="PG_TEST_URL not set")
def test_multi_engine_sqlite_postgres_csv_together(make_analyst, registry, settings, tmp_path):
    from analyst.profiler import profile_source
    pg = registry.connect(os.environ["PG_TEST_URL"], "olistpg")
    pg.profile = profile_source(pg, settings, use_cache=False)
    csv = tmp_path / "targets.csv"
    csv.write_text("region,target\nSP,100\nRJ,50\n")
    up = registry.upload([csv], "targets")
    up.profile = profile_source(up, settings, use_cache=False)
    a, llm, s = make_analyst([("orders per status", sql_reply("SELECT order_status, COUNT(*) AS orders FROM orders GROUP BY 1 ORDER BY 2 DESC")),
                              ("sales target", sql_reply("SELECT region, target FROM targets ORDER BY target DESC"))], both=False)
    for x in (pg, up):
        a.profiles[x.id] = x.profile
        a.vocab.add_profile(x.id, x.profile)
    a.vocab.finalize()
    r, _ = ask(a, s, "orders per status in the olistpg database")
    assert r["source"]["dialect"] == "postgresql" and r["status"] == "ok"
    r, _ = ask(a, s, "what is the sales target by region")
    assert r["source"]["dialect"] == "duckdb" and r["status"] == "ok" and r["rows"][0][0] == "SP"
    for x in (pg, up):
        registry.remove(x.id)


def test_refusal_retried_once_with_full_schema(make_analyst):
    """A 'data not available' refusal caused by schema selection leaving a table out is retried with the whole schema."""
    seen = []

    def reply(user, fail):
        seen.append("order_items" in user)
        return sql_reply("SELECT COUNT(*) AS items FROM order_items") if "order_items" in user else json.dumps(
            {"action": "refuse", "reason": "Order items are not available in the schema."})

    a, llm, s = make_analyst([("lowest average review score by state", reply)], both=False)
    r, _ = ask(a, s, "lowest average review score by state")
    assert r["status"] == "ok" and len(seen) >= 1
    if not seen[0]:                                           # first call lacked the table -> second call had it
        assert seen[-1] is True