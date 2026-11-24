"""
Domain word correction.

Speech recognition mishears the names that matter most here: cities, product categories, people, artists.
This module compares the transcript with the REAL values stored in the connected databases and repairs misheard
words BEFORE any SQL is written.

    heard:  "revenue for saw paulo customers"          ->  "revenue for sao paulo customers"
    heard:  "sales of bed bath tabel"                  ->  "sales of bed_bath_table"

How a span of the transcript is matched to a stored value:
  1. exact match after normalisation (lower-case, no accents, punctuation and underscores become spaces);
  2. fuzzy match = 50% character similarity + 50% sound similarity (Metaphone codes), also tried with the
     spaces removed so "curry tiba" can match "curitiba";
  3. partial match: "furniture" -> "furniture_decor" is not replaced, it is offered as a hint to the SQL writer.
Function words and the schema's own vocabulary (table / column names) are never "corrected".
If two different values are about equally good, the hit is flagged ambiguous so the system can ask by voice.
"""
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field

import jellyfish
from rapidfuzz import fuzz, process

COMMON = set("""
a an the of in on at to for by with from and or but nor not no is are was were be been being am do does did done have has
had having how what which who whom whose when where why whether many much most least more less fewer top bottom best worst
highest lowest largest smallest biggest greatest average mean median total sum count number amount per each every all any
some show tell give list find get display compare rank sort please me my mine i you your we our it its their there here only
also just again same now then than between over under above below percent percentage ratio share trend growth change
difference last next previous first second third this that these those year years month months week weeks day days quarter
quarters today yesterday tomorrow ago before after during since until recent recently lately overall single other another
break down up out off into per so as if about around roughly approximately can could would should will shall may might
january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept
oct nov dec monday tuesday wednesday thursday friday saturday sunday group grouped breakdown filter sorted ordered
one two three four five six seven eight nine ten hundred thousand million billion zero both either neither such like
name names thing things stuff data database table tables column columns row rows record records
sales sale sold selling revenue revenues income profit profits earnings earned spend spending spent cost costs price prices
expensive cheap cheapest popular frequent common rate rates score scores rating ratings late early fast slow long short
large small big new old active high low good bad buy bought purchase purchases purchased cancelled canceled
""".split())

_TOKEN = re.compile(r"[A-Za-z0-9À-ɏ]+(?:['’][A-Za-z]+)?")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("'", "").replace("’", "")
    text = re.sub(r"[_\-/.,&:;+]+", " ", text)
    text = re.sub(r"[^a-z0-9 ]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def phon(normed: str) -> str:
    return " ".join((jellyfish.metaphone(w) or w) for w in normed.split())


@dataclass
class Location:
    source: str
    table: str
    column: str
    count: int


@dataclass
class Hit:
    span: str                 # text as heard
    start: int
    end: int
    value: str                # canonical stored spelling (most frequent)
    kind: str                 # exact | fuzzy | partial
    score: float
    spellings: list = field(default_factory=list)       # every raw spelling that normalises the same
    locations: list = field(default_factory=list)       # where the value lives (most frequent first)
    alternatives: list = field(default_factory=list)    # [(value, score)] other plausible values
    ambiguous: bool = False
    candidates: list = field(default_factory=list)      # partial hits: several possible full values

    @property
    def changed(self) -> bool:
        return self.kind == "fuzzy" and norm(self.span) != norm(self.value)

    def to_dict(self):
        return {"span": self.span, "value": self.value, "kind": self.kind, "score": round(self.score, 1),
                "changed": self.changed, "ambiguous": self.ambiguous,
                "where": [f"{l.table}.{l.column}" for l in self.locations[:3]],
                "alternatives": [a for a, _ in self.alternatives[:3]], "candidates": self.candidates[:5]}


@dataclass
class CorrectionResult:
    original: str
    corrected: str
    hits: list = field(default_factory=list)
    ms: float = 0.0

    @property
    def changes(self):
        return [h for h in self.hits if h.changed]


def _inflection_variant(a: str, b: str) -> bool:
    """Same long stem, different endings (deliver-ies / deliver-ed)."""
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k >= 5 and len(a) - k >= 2 and len(b) - k >= 2


class VocabIndex:
    """All text values of all connected sources, searchable by sound and spelling."""

    def __init__(self):
        self.by_norm: dict[str, list] = {}       # norm -> [(source, table, column, raw, count)]
        self.token_index: dict[str, set] = {}    # token -> {norm}   (for partial matches)
        self.norms: list[str] = []
        self.phons: list[str] = []
        self.phon_nospace: list[str] = []
        self.nospace: list[str] = []
        self.schema_words: set[str] = set()
        self.max_words = 1
        self._cache: dict = {}
        self._dirty = False

    # -- building -----------------------------------------------------------------------------------------
    def add_profile(self, source_id: str, profile):
        for key, items in profile.values.items():
            table, column = key.rsplit(".", 1)
            tinfo = profile.tables.get(table)
            col = tinfo.col(column) if tinfo else None
            if col is not None and col.pii:
                continue
            small = len(items) <= 30            # a categorical column (status, type, country ...)
            for raw, count in items:
                n = norm(raw)
                if len(n) < 2 or n.isdigit():
                    continue
                self.by_norm.setdefault(n, []).append((source_id, table, column, raw, count, small))
        for t in profile.tables.values():
            for w in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", t.name).lower()):
                if len(w) >= 3:
                    self.schema_words.add(w)
                    self.schema_words.add(w.rstrip("s"))
            for c in t.columns:
                for w in re.split(r"[^a-z0-9]+", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", c.name).lower()):
                    if len(w) >= 3:
                        self.schema_words.add(w)
                        self.schema_words.add(w.rstrip("s"))
        self._dirty = True

    def remove_source(self, source_id: str):
        for n in list(self.by_norm):
            kept = [e for e in self.by_norm[n] if e[0] != source_id]
            if kept:
                self.by_norm[n] = kept
            else:
                del self.by_norm[n]
        self._dirty = True

    def finalize(self):
        if not self._dirty:
            return
        self.norms = list(self.by_norm)
        self.nospace = [n.replace(" ", "") for n in self.norms]
        self.phons = [phon(n) for n in self.norms]
        self.phon_nospace = [p.replace(" ", "") for p in self.phons]
        self.token_index = {}
        for n in self.norms:
            words = n.split()
            self.max_words = max(self.max_words, min(len(words), 6))
            if len(words) >= 2:
                for w in words:
                    if len(w) >= 4 and w not in COMMON:
                        self.token_index.setdefault(w, set()).add(n)
        self._cache.clear()
        self._dirty = False

    def __len__(self):
        return len(self.by_norm)

    # -- value info ---------------------------------------------------------------------------------------------
    def _info(self, n: str):
        entries = self.by_norm[n]
        by_raw: dict[str, int] = {}
        for _s, _t, _c, raw, cnt, _sm in entries:
            by_raw[raw] = by_raw.get(raw, 0) + cnt
        spellings = sorted(by_raw, key=lambda r: -by_raw[r])
        locs: dict = {}
        for s, t, c, _raw, cnt, _sm in entries:
            locs[(s, t, c)] = locs.get((s, t, c), 0) + cnt
        locations = [Location(s, t, c, cnt) for (s, t, c), cnt in sorted(locs.items(), key=lambda kv: -kv[1])]
        return spellings, locations, sum(by_raw.values())

    # -- matching ---------------------------------------------------------------------------------------------
    def _fuzzy(self, span_norm: str):
        """Best candidates for one span: [(norm, score)] sorted, thresholds depend on length."""
        if span_norm in self._cache:
            return self._cache[span_norm]
        compact = span_norm.replace(" ", "")
        if len(compact) < 3:
            return []
        sp = phon(span_norm).replace(" ", "")
        cand = {}
        for choices, query in ((self.norms, span_norm), (self.nospace, compact)):
            for _s, sc, idx in process.extract(query, choices, scorer=fuzz.ratio, limit=8, score_cutoff=62):
                cand[idx] = True
        if sp:
            for _s, sc, idx in process.extract(sp, self.phon_nospace, scorer=fuzz.ratio, limit=8, score_cutoff=72):
                cand[idx] = True
        out = []
        need = 80 if len(compact) >= 9 else 84 if len(compact) >= 6 else 90
        for idx in cand:
            n = self.norms[idx]
            edit = max(fuzz.ratio(span_norm, n), fuzz.ratio(compact, self.nospace[idx]))
            ph = fuzz.ratio(sp, self.phon_nospace[idx]) if sp else 0
            if edit < 62 or ph < 70:
                continue
            # wildly different lengths are not misheard versions of each other
            if abs(len(compact) - len(self.nospace[idx])) > max(3, 0.34 * len(self.nospace[idx])):
                continue
            if " " in span_norm and " " not in n and fuzz.ratio(compact, self.nospace[idx]) < 88:
                continue            # two spoken words are only one stored word when they spell it ("head phones" -> headphones)
            if " " not in span_norm and " " not in n and _inflection_variant(span_norm, n):
                continue            # "deliveries" vs "delivered": a different form of a real word, not a mishearing
            score = 0.5 * edit + 0.5 * ph
            if score >= need:
                out.append((n, score))
        # among near-equal candidates prefer the value that occurs far more often (rio de janeiro over a rare misspelling)
        out.sort(key=lambda x: -(x[1] + min(3.0, 0.6 * math.log10(1 + sum(e[4] for e in self.by_norm[x[0]])))))
        self._cache[span_norm] = out[:5]
        return out[:5]

    def correct(self, text: str, extra_protected: set | None = None) -> CorrectionResult:
        t0 = time.perf_counter()
        self.finalize()
        protected = self.schema_words | (extra_protected or set())
        toks = [(m.group(), m.start(), m.end(), norm(m.group())) for m in _TOKEN.finditer(text)]
        n = len(toks)
        maxlen = max(1, min(self.max_words, 6))
        exact, fuzzy = [], []

        def weak(tn: str) -> bool:      # a token that cannot start or end a value span
            return (not tn) or tn in COMMON or tn.isdigit()

        # 1) exact matches (all spans; longest wins later)
        for i in range(n):
            for L in range(min(maxlen, n - i), 0, -1):
                span = " ".join(t[3] for t in toks[i:i + L])
                if not span or span not in self.by_norm:
                    continue
                if L == 1 and toks[i][3].isdigit():
                    continue
                if L == 1 and toks[i][3] in COMMON and not any(e[5] for e in self.by_norm[span]):
                    continue        # a plain word like "top" or "sales" is only a value if a categorical column holds it
                if L == 1 and len(toks[i][3]) < 2:
                    continue
                exact.append((i, i + L, span))
        taken = [False] * n
        hits: list[Hit] = []
        for i, j, span in sorted(exact, key=lambda e: (-(e[1] - e[0]), e[0])):
            if any(taken[i:j]):
                continue
            for k in range(i, j):
                taken[k] = True
            spellings, locs, _cnt = self._info(span)
            hits.append(Hit(text[toks[i][1]:toks[j - 1][2]], toks[i][1], toks[j - 1][2], spellings[0], "exact", 100.0, spellings, locs))

        # 2) fuzzy matches on what is left
        for i in range(n):
            if taken[i]:
                continue
            for L in range(min(maxlen + 1, n - i), 0, -1):
                if any(taken[i:i + L]):
                    continue
                seg = toks[i:i + L]
                weak_end = weak(seg[0][3]) or weak(seg[-1][3])
                if weak_end and (L < 2 or weak(seg[0][3]) and weak(seg[-1][3])):
                    continue
                if all(t[3] in protected or t[3].rstrip("s") in protected for t in seg):
                    continue
                span = " ".join(t[3] for t in seg)
                cands = self._fuzzy(span)
                if weak_end:
                    cands = [c for c in cands if c[1] >= 88]     # a function word at the edge needs strong evidence
                if not cands:
                    continue
                fuzzy.append((i, i + L, span, cands))
        # best first: score, then longer span
        for i, j, span, cands in sorted(fuzzy, key=lambda f: -(f[3][0][1] + 3.0 * (f[1] - f[0] - 1))):
            if any(taken[i:j]):
                continue
            ranked = []
            for cn, sc in cands:
                _sp, _locs, total = self._info(cn)
                ranked.append((sc + 0.4 * math.log10(1 + total), cn, sc))
            ranked.sort(reverse=True)
            _r, best, best_sc = ranked[0]
            spellings, locs, _ = self._info(best)
            alts = [(self._info(cn)[0][0], sc) for _r2, cn, sc in ranked[1:4]]
            ambiguous = bool(alts) and (best_sc - ranked[1][2]) < 3.0 and ranked[1][1] != best
            for k in range(i, j):
                taken[k] = True
            hits.append(Hit(text[toks[i][1]:toks[j - 1][2]], toks[i][1], toks[j - 1][2], spellings[0], "fuzzy",
                            best_sc, spellings, locs, alts, ambiguous))

        # 3) partial matches: hint only ("furniture" -> furniture_decor)
        for i in range(n):
            if taken[i]:
                continue
            w = toks[i][3]
            if len(w) < 4 or w in COMMON or w in protected or w.rstrip("s") in protected:
                continue
            fulls = self.token_index.get(w) or self.token_index.get(w.rstrip("s"))
            if not fulls:
                continue
            ranked = sorted(fulls, key=lambda f: -self._info(f)[2])[:6]
            spell, locs, _ = self._info(ranked[0])
            taken[i] = True
            hits.append(Hit(toks[i][0], toks[i][1], toks[i][2], spell[0], "partial", 60.0, spell, locs,
                            candidates=[self._info(f)[0][0] for f in ranked]))

        hits.sort(key=lambda h: h.start)
        corrected = text
        for h in sorted(hits, key=lambda h: -h.start):
            if h.kind == "fuzzy":
                corrected = corrected[:h.start] + h.value + corrected[h.end:]
        return CorrectionResult(text, corrected, hits, (time.perf_counter() - t0) * 1000)


# Speech recognisers often mishear the short command word "top" (and friends) before an entity or a number.
_CMD_FIX = re.compile(r"\b(?:talk|tap|tops|stop|taught|tom|tub|tab)\b(?=\s+(?:\d+|one|two|three|five|ten|twenty|customers?|products?|sellers?|categories|category|cities|states|orders?|items?|artists?|tracks?|employees?|countries|regions?))", re.I)


def fix_command_words(text: str) -> str:
    return _CMD_FIX.sub("top", text)
