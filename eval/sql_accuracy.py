"""
Question -> SQL execution accuracy on the Olist question set (eval/olist_questions.json, gold SQL executed on the same database).
  python -m eval.sql_accuracy            uses the configured LLM (needs LLM_API_KEY)  <- the real measurement
  python -m eval.sql_accuracy --oracle   uses a fake model that returns the gold SQL (checks the harness + pipeline only)
Follow-up questions run in one conversation chain, so they test 'edit the previous query'.
"""
import argparse
import json
import time

from eval.common import ROOT, build, pct, result_matches, save
from analyst.session import Session
from tests.fakes import FakeLLM, sql_reply


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--oracle", action="store_true"); ap.add_argument("--source"); ap.add_argument("--pause", type=float, default=3.0)
    ap.add_argument("--from-id", type=int, default=0, help="run only questions with id >= this and merge them into the saved results (use after a rate limit)")
    args = ap.parse_args()
    items = json.load(open(ROOT / "eval" / "olist_questions.json"))
    fake = FakeLLM([(it["q"].lower().rstrip("?.!"), sql_reply(it["sql"])) for it in items]) if args.oracle else None
    a, s, reg, src = build(args.source, fake_llm=fake)
    sess, last_chain, rows_out, by_level = None, None, [], {}
    prior = []
    outfile = ROOT / "eval" / "results" / ("sql_accuracy_oracle.json" if args.oracle else "sql_accuracy.json")
    if args.from_id and outfile.exists():
        prior = [r for r in json.load(open(outfile))["items"] if r["id"] < args.from_id]
    for it in items:
        if it["id"] < args.from_id:
            continue
        chain = it.get("chain")
        if sess is None or chain != last_chain or not chain:
            sess = Session("e")
        last_chain = chain
        gold_cols, gold_rows, *_ = src.run(it["sql"], 5000)
        clar = 0
        r = a.process(sess, it["q"], speak=False)
        while r["status"] == "clarify" and clar < 2:       # a clarifying question: answer with the first offered option
            clar += 1
            r = a.process(sess, r["clarify"]["options"][0] if r["clarify"]["options"] else "the first one", speak=False)
        ok = r["status"] == "ok" and result_matches(r["rows"], gold_rows)
        L = by_level.setdefault(it["level"], [0, 0]); L[0] += ok; L[1] += 1
        rows_out.append({"id": it["id"], "level": it["level"], "q": it["q"], "ok": ok, "status": r["status"], "repairs": len(r.get("attempts") or []),
                         "clarifications": clar, "error": r.get("error"), "message": (r.get("spoken") or [None])[0], "sql": r.get("sql"), "gold": it["sql"], "ms": r["timings"].get("total_ms")})
        if not args.oracle:
            time.sleep(args.pause)                          # stay under the provider's tokens-per-minute limit
        print(f"{'PASS' if ok else 'FAIL'}  [{it['level']:<8}] {it['q']}")
    rows_out = prior + rows_out
    by_level = {}
    for r in rows_out:
        L = by_level.setdefault(r["level"], [0, 0]); L[0] += r["ok"]; L[1] += 1
    n = len(rows_out); ok = sum(r["ok"] for r in rows_out)
    print(f"\nExecution accuracy: {ok}/{n} = {pct(ok, n)}   model: {a.llm.describe()}")
    for k, (g, t) in by_level.items():
        print(f"   {k:<9} {g}/{t}")
    print(f"   answers that needed self-repair: {sum(1 for r in rows_out if r['repairs'])}; clarifications asked: {sum(r['clarifications'] for r in rows_out)}")
    save("sql_accuracy_oracle.json" if args.oracle else "sql_accuracy.json",
         {"model": a.llm.describe(), "accuracy": ok / n, "by_level": {k: f"{g}/{t}" for k, (g, t) in by_level.items()}, "items": rows_out})


if __name__ == "__main__":
    main()