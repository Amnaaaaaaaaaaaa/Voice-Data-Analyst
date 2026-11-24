"""Shared helpers for the evaluation scripts."""
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "eval" / "results"
RESULTS.mkdir(exist_ok=True, parents=True)

from analyst.asr import ASR            # noqa: E402
from analyst.config import load_settings  # noqa: E402
from analyst.llm import LLM            # noqa: E402
from analyst.pipeline import Analyst   # noqa: E402
from analyst.session import Session    # noqa: E402
from analyst.sources import Registry   # noqa: E402
from analyst.tts import TTS            # noqa: E402


def build(source_spec: str | None = None, with_audio: bool = False, fake_llm=None, name: str = "olist"):
    s = load_settings()
    reg = Registry(s)
    llm = fake_llm or LLM(s)
    asr = ASR(s) if with_audio else None
    tts = TTS(s) if with_audio else None
    if with_audio:
        if not asr.load():
            raise SystemExit(f"Whisper could not be loaded: {asr.error}\nRun: python scripts/download_models.py")
        if not tts.load():
            raise SystemExit(f"Kokoro could not be loaded: {tts.error}\nRun: python scripts/download_models.py")
    a = Analyst(s, reg, llm, asr, tts)
    spec = source_spec or str(next(p for p in (ROOT / "data/olist.sqlite", ROOT / "data/demo/olist_demo.sqlite") if p.exists()))
    src = reg.connect(spec, name)
    a.attach(src)
    return a, s, reg, src


def norm_cell(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, str):
        return v.strip().lower()
    return v


def result_matches(got_rows, gold_rows, ordered=False) -> bool:
    """Execution accuracy: same set of rows (numbers to 2 decimals; column names and order of rows ignored unless the gold query orders)."""
    g = [tuple(norm_cell(v) for v in r) for r in got_rows]
    t = [tuple(norm_cell(v) for v in r) for r in gold_rows]
    if len(g) != len(t):
        return False
    if g == t:
        return True
    if sorted(map(repr, g)) == sorted(map(repr, t)):
        return True
    # extra columns in the answer are fine if the gold columns are all present in order-insensitive form
    if g and t and len(g[0]) > len(t[0]):
        for idx in _col_subsets(len(g[0]), len(t[0])):
            if sorted(map(repr, [tuple(r[i] for i in idx) for r in g])) == sorted(map(repr, t)):
                return True
    return False


def _col_subsets(n, k):
    from itertools import permutations
    return permutations(range(n), k) if n <= 6 else []


def pct(x, n):
    return f"{100 * x / n:.1f}%" if n else "n/a"


def percentile(vals, p):
    if not vals:
        return float("nan")
    vals = sorted(vals)
    return vals[min(len(vals) - 1, max(0, math.ceil(p / 100 * len(vals)) - 1))]


def save(name: str, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
