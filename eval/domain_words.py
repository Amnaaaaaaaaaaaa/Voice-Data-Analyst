"""
Domain-word accuracy BEFORE vs AFTER correction (requirement 10).

Test set: questions built around real values from the connected database (cities, categories, statuses, payment types, states, ...).
Metric: the question counts as correct when the stored value (compared after normalisation) is present in the text.
   before = the text as recognised, after = the text after domain correction.
Also reported: false corrections on clean questions (text that was already right and must not be changed).

Modes
  python -m eval.domain_words              SIMULATED mishearings (rule-based phonetic noise, seeded). Fast, needs no models.
  python -m eval.domain_words --audio      REAL pipeline: Kokoro speaks each question, Whisper transcribes it, with and without
                                           vocabulary biasing, then correction. Needs the downloaded models (scripts/download_models.py).
The simulated mode is a controlled stress test, NOT a measurement of Whisper; use --audio for the number to put in the report.
"""
import argparse
import random
import re

import numpy as np

from eval.common import build, pct, save
from analyst.correction import norm

TEMPLATES = ["how many orders came from {v}", "what is the total revenue for {v}", "show me the average price in {v}",
             "which month had the most sales in {v}", "how many customers are in {v}", "give me the top products for {v}",
             "what is the average review score for {v}"]
STATUS_T = ["how many orders are {v}", "what share of orders are {v}"]
CLEAN_FILLER = ["what is the total number of orders", "how many sellers are there", "average review score by state",
                "show monthly revenue for last year", "which payment type is used the most", "how many orders were delivered late",
                "what are the top ten categories by revenue", "how many customers placed more than one order"]

SUBS = [("ph", "f"), ("c", "k"), ("z", "s"), ("th", "t"), ("ou", "o"), ("ei", "ay"), ("ao", "ow"), ("x", "ks"), ("ge", "je"), ("qu", "kw"), ("v", "b"), ("ll", "y"), ("h", "")]
VOWELS = "aeiou"
SWAP = {"a": "o", "o": "a", "e": "i", "i": "e", "u": "o"}


def mishear(value: str, rng: random.Random, level: int) -> str:
    """Rule-based stand-in for ASR errors on unusual names: sound-alike substitutions, vowel swaps, word splits, dropped endings."""
    words = norm(value).split()
    for _ in range(level):
        kind = rng.choice(["sub", "vowel", "split", "drop", "word"])
        i = rng.randrange(len(words))
        w = words[i]
        if kind == "sub":
            c = [(a, b) for a, b in SUBS if a in w]
            if c:
                a, b = rng.choice(c); words[i] = w.replace(a, b, 1)
        elif kind == "vowel":
            pos = [j for j, ch in enumerate(w) if ch in SWAP]
            if pos:
                j = rng.choice(pos); words[i] = w[:j] + SWAP[w[j]] + w[j + 1:]
        elif kind == "split" and len(w) >= 8:
            j = rng.randrange(3, len(w) - 2); words[i:i + 1] = [w[:j], w[j:]]
        elif kind == "drop" and len(w) >= 5:
            words[i] = w[:-1]
        elif kind == "word" and len(w) >= 4:
            j = rng.randrange(1, len(w) - 1); words[i] = w[:j] + w[j + 1:]
    return " ".join(words)


def pick_values(vocab, per_kind: int, rng: random.Random):
    cats, locs = [], []
    for n, entries in vocab.by_norm.items():
        raw = entries[0][3]
        if not (4 <= len(n) <= 30) or n.isdigit() or " " not in n and len(n) < 5:
            continue
        col = entries[0][2].lower()
        tot = sum(e[4] for e in entries)
        (cats if any(e[5] for e in entries) else locs).append((n, raw, col, tot))
    locs.sort(key=lambda x: -x[3]); cats.sort(key=lambda x: -x[3])
    chosen = locs[:per_kind * 3] + cats[:per_kind * 2]
    rng.shuffle(chosen)
    return chosen[:per_kind * 4]


def build_cases(vocab, n_cases: int, level: int, seed: int):
    rng = random.Random(seed)
    vals = pick_values(vocab, max(10, n_cases // 4), rng)
    cases = []
    for i in range(n_cases):
        n, raw, col, _ = vals[i % len(vals)]
        tpl = rng.choice(STATUS_T if "status" in col else TEMPLATES)
        gold = norm(raw)
        cases.append({"gold": gold, "template": tpl, "clean": tpl.format(v=gold), "heard": tpl.format(v=mishear(raw, rng, level))})
    return cases


def has_value(text: str, gold: str) -> bool:
    return f" {gold} " in f" {norm(text)} "


def resample(pcm24, sr):
    idx = np.linspace(0, len(pcm24) - 1, int(len(pcm24) * 16000 / sr))
    return np.interp(idx, np.arange(len(pcm24)), pcm24.astype(np.float32)).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", action="store_true"); ap.add_argument("--n", type=int, default=120); ap.add_argument("--source")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    a, s, reg, src = build(args.source, with_audio=args.audio)
    V = a.vocab
    out = {"mode": "audio (Kokoro -> Whisper)" if args.audio else "simulated mishearings", "n": args.n}

    if not args.audio:
        for level in (1, 2):
            cases = build_cases(V, args.n, level, args.seed)
            before = sum(has_value(c["heard"], c["gold"]) for c in cases)
            after = sum(has_value(V.correct(c["heard"]).corrected, c["gold"]) for c in cases)
            changed_wrong = sum(1 for c in cases if V.correct(c["clean"]).corrected != c["clean"])
            out[f"noise_level_{level}"] = {"before": before, "after": after, "n": len(cases), "examples": [(c["heard"], V.correct(c["heard"]).corrected, c["gold"]) for c in cases[:6]]}
            print(f"[simulated, {level} sound-alike edit(s) per value]  before correction {pct(before, len(cases))}   after {pct(after, len(cases))}   (n={len(cases)})")
        out["bias_effect"] = "not measured in simulated mode"
    else:
        cases = build_cases(V, args.n, 0, args.seed)
        res = {"raw_nobias": 0, "raw_bias": 0, "corr_nobias": 0, "corr_bias": 0}
        asr, tts = a.asr, a.tts
        rows = []
        for c in cases:
            pcm, sr, _ = tts.synth(c["clean"])
            pcm16 = resample(pcm, sr).tobytes()
            asr.prompt = ""; t0, _ = asr.transcribe(pcm16)
            asr.set_prompt(V); t1, _ = asr.transcribe(pcm16)
            res["raw_nobias"] += has_value(t0, c["gold"]); res["raw_bias"] += has_value(t1, c["gold"])
            res["corr_nobias"] += has_value(V.correct(t0).corrected, c["gold"]); res["corr_bias"] += has_value(V.correct(t1).corrected, c["gold"])
            rows.append({"gold": c["gold"], "said": c["clean"], "whisper": t0, "whisper_biased": t1, "corrected": V.correct(t0).corrected})
        n = len(cases)
        for k, v in res.items():
            print(f"{k:<12} {v}/{n} = {pct(v, n)}")
        out.update(res, rows=rows)
    # false corrections on clean questions that contain no database value
    clean = CLEAN_FILLER + [c["clean"] for c in build_cases(V, 60, 0, 99)]
    fc = [q for q in clean if V.correct(q).corrected != q]
    out["false_corrections"] = {"changed": len(fc), "total": len(clean), "items": fc[:10]}
    print(f"False corrections on already-correct questions: {len(fc)}/{len(clean)}")
    save("domain_words_audio.json" if args.audio else "domain_words_simulated.json", out)


if __name__ == "__main__":
    main()
