"""
Latency per stage, measured from the END of the spoken question (requirement 10).
  python -m eval.latency --audio      full path: Kokoro speaks the question -> Whisper -> pipeline -> Kokoro answers (your laptop)
  python -m eval.latency              text path (no ASR; useful with a real LLM, or with --oracle to see the non-LLM overhead)
Reports median / p90 for: speech recognition, word correction, schema selection, SQL generation (LLM), SQL validation+repair,
query execution, insight (LLM), voice synthesis, and the headline number: end of question -> first spoken audio.
"""
import argparse
import json

from eval.common import ROOT, build, percentile, save
from eval.domain_words import resample
from analyst.session import Session
from tests.fakes import FakeLLM, sql_reply

STAGES = [("asr_ms", "speech recognition (local)"), ("correction_ms", "domain-word correction"), ("schema_ms", "schema selection + routing"),
          ("llm_sql_ms", "SQL generation (LLM)"), ("repair_ms", "SQL validation + repair"), ("execute_ms", "query execution"),
          ("explain_ms", "insight wait (LLM)"), ("tts_ms", "voice synthesis (local)"), ("time_to_first_audio_ms", "END OF QUESTION -> FIRST AUDIO"),
          ("total_ms", "end of question -> all audio done")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--audio", action="store_true"); ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--source")
    args = ap.parse_args()
    items = [i for i in json.load(open(ROOT / "eval" / "olist_questions.json")) if i["level"] != "followup"][: args.n]
    fake = FakeLLM([(i["q"].lower().rstrip("?.!"), sql_reply(i["sql"])) for i in items]) if args.oracle else None
    a, s, reg, src = build(args.source, with_audio=args.audio, fake_llm=fake)
    import time
    runs = []
    for k, it in enumerate(items):
        sess = Session("l")
        if args.audio:
            pcm, sr, _ = a.tts.synth(it["q"])
            pcm16 = resample(pcm, sr).tobytes()
            t_end = time.perf_counter()                      # the question has just ended
            text, asr_ms = a.asr.transcribe(pcm16)
            r = a.process(sess, text, t_end=t_end, asr_ms=asr_ms, speak=True)
        else:
            r = a.process(sess, it["q"], speak=bool(a.tts))
        if k == 0 and args.audio:
            continue                                         # first run warms caches; not counted
        runs.append(r["timings"])
    table = {}
    print(f"{'stage':<40}{'median':>10}{'p90':>10}{'max':>10}    (ms, n={len(runs)})")
    for key, label in STAGES:
        vals = [t[key] for t in runs if key in t]
        if not vals:
            continue
        table[key] = {"median": percentile(vals, 50), "p90": percentile(vals, 90), "max": max(vals), "n": len(vals)}
        print(f"{label:<40}{table[key]['median']:>10.0f}{table[key]['p90']:>10.0f}{table[key]['max']:>10.0f}")
    save("latency_audio.json" if args.audio else ("latency_oracle.json" if args.oracle else "latency_text.json"),
         {"mode": "audio" if args.audio else "text", "llm": a.llm.describe(), "asr": s.asr_model, "stages": table, "runs": runs})


if __name__ == "__main__":
    main()
