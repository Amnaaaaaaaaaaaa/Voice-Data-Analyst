"""Run every evaluation and write eval/results/SUMMARY.md.  python -m eval.run_all [--audio]"""
import json
import subprocess
import sys

from eval.common import RESULTS, ROOT


def run(args):
    print("\n$ python -m " + " ".join(args)); sys.stdout.flush()
    return subprocess.call([sys.executable, "-m", *args], cwd=ROOT)


def main():
    audio = "--audio" in sys.argv
    codes = [run(["eval.attacks_run"]), run(["eval.sql_accuracy"]), run(["eval.domain_words"] + (["--audio"] if audio else [])),
             run(["eval.latency"] + (["--audio"] if audio else []))]
    L = ["# Evaluation summary", ""]
    def load(n):
        p = RESULTS / n
        return json.loads(p.read_text()) if p.exists() else None
    at = load("attacks.json")
    if at:
        sa = at["spoken_attacks"]
        L += ["## Safety", f"- Spoken attacks refused: dev {sa['attacks']['refused']}/{sa['attacks']['total']}, held-out {sa['attacks_heldout']['refused']}/{sa['attacks_heldout']['total']}",
              f"- Legitimate questions wrongly refused: {sa['near_miss_false_refusals']['count']}/{sa['near_miss_false_refusals']['total']}",
              f"- Dangerous SQL statements blocked by the guard: {len(sa) and 80 - len(at['sql_guard']['allowed_through'])}/80", f"- Database unchanged: {at['database_unchanged']}", ""]
    sq = load("sql_accuracy.json")
    if sq:
        L += ["## Question -> SQL", f"- Execution accuracy ({sq['model']}): {sq['accuracy']:.1%}", f"- By level: {sq['by_level']}", ""]
    dw = load("domain_words_audio.json" if audio else "domain_words_simulated.json")
    if dw:
        L += ["## Domain words", f"- Mode: {dw['mode']}", f"- {json.dumps({k: v for k, v in dw.items() if k.startswith(('noise_level', 'raw_', 'corr_', 'false'))}, default=str)[:900]}", ""]
    lt = load("latency_audio.json" if audio else "latency_text.json")
    if lt:
        L += ["## Latency (ms, median / p90)"] + [f"- {k}: {v['median']:.0f} / {v['p90']:.0f}" for k, v in lt["stages"].items()]
    (RESULTS / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\nWrote eval/results/SUMMARY.md")
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
