"""
The orchestrator: one spoken question in, one spoken + visual answer out.

  text -> question guard -> domain correction -> follow-up / clarification state -> source routing + schema selection
       -> NL->SQL -> SQL guard + execution with self-repair -> chart/table -> spoken explanation (local TTS)

Every stage is timed. 'time to first audio' is measured from the END of the user's question.
"""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import clarify, guard, nl2sql, present, repair, schema_select
from .correction import VocabIndex, fix_command_words
from .llm import LLM, LLMError
from .profiler import profile_source
from .session import Pending, Session
from .tts import chunk_for_speech

META = re.compile(r"\b(what (?:data|tables?|databases?|sources?|columns?)|which (?:data|tables?|databases?|sources?)|what can i ask|what do you (?:know|have)|"
                  r"what(?:'s| is) (?:in|available)|(?:describe|summari[sz]e|tell me about) (?:the |this |my )?(?:data|database|schema|sources?)|"
                  r"what(?:'s| is) connected|list (?:the )?(?:tables|sources|databases))\b", re.I)


class Timer:
    def __init__(self, t_end: float, asr_ms: float = 0.0):
        self.t_end = t_end
        self.stages = {"asr_ms": round(asr_ms, 1)} if asr_ms else {}
        self.first_audio = None

    def mark(self, name, ms):
        self.stages[name] = round(self.stages.get(name, 0) + ms, 1)

    def first_audio_now(self):
        if self.first_audio is None:
            self.first_audio = time.perf_counter()
            self.stages["time_to_first_audio_ms"] = round((self.first_audio - self.t_end) * 1000, 1)


class Stage:
    def __init__(self, timer, name):
        self.t, self.name = timer, name

    def __enter__(self):
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        self.t.mark(self.name, (time.perf_counter() - self.t0) * 1000)


class Analyst:
    def __init__(self, settings, registry, llm: LLM, asr=None, tts=None):
        self.settings, self.registry, self.llm, self.asr, self.tts = settings, registry, llm, asr, tts
        self.vocab = VocabIndex()
        self.profiles: dict = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=2)

    # ---- sources ---------------------------------------------------------------------------------------------
    def attach(self, source, progress=None):
        source.profiling = "running"
        try:
            prof = profile_source(source, self.settings, progress)
            source.profile = prof
            with self._lock:
                self.profiles[source.id] = prof
                self.vocab.remove_source(source.id)
                self.vocab.add_profile(source.id, prof)
                self.vocab.finalize()
            source.profiling = "ready"
            if self.asr is not None and hasattr(self.asr, "set_prompt"):
                self.asr.set_prompt(self.vocab)
        except Exception:
            source.profiling = "failed"
            raise
        return prof

    def detach(self, source_id: str):
        with self._lock:
            self.profiles.pop(source_id, None)
            self.vocab.remove_source(source_id)
            self.vocab.finalize()
        self.registry.remove(source_id)
        if self.asr is not None and hasattr(self.asr, "set_prompt"):
            self.asr.set_prompt(self.vocab)

    # ---- speaking ---------------------------------------------------------------------------------------------
    def _say(self, emit, tm: Timer, spoken: list, text: str, speak: bool):
        spoken.append(text)
        emit("say", {"text": text, "seq": len(spoken)})
        if not speak:
            return
        if self.tts is not None and self.tts.available:
            for piece in chunk_for_speech(speech_clean(text)):
                try:
                    pcm, sr, ms = self.tts.synth(piece)
                    tm.mark("tts_ms", ms)
                    tm.first_audio_now()
                    emit("audio", {"pcm": pcm.tobytes(), "sr": sr, "seq": len(spoken), "text": piece})
                except Exception as e:  # noqa: BLE001
                    emit("warn", {"message": f"Text-to-speech failed: {e}"})
                    break
        else:
            tm.first_audio_now()      # browser voice fallback: speech starts as soon as the UI receives the text
            emit("say_browser", {"text": text, "seq": len(spoken)})

    # ---- one turn -------------------------------------------------------------------------------------------------
    def process(self, session: Session, text: str, *, t_end: float | None = None, asr_ms: float = 0.0,
                emit=lambda *a, **k: None, speak: bool = True, trace: dict | None = None) -> dict:
        tm = Timer(t_end or time.perf_counter(), asr_ms)
        out = {"status": "error", "heard": text, "corrected": text, "spoken": [], "timings": tm.stages}
        spoken = out["spoken"]
        try:
            self._turn(session, text, tm, emit, speak, out)
        except Exception as e:  # noqa: BLE001 - never crash the session on one bad turn
            out["status"] = "error"
            out["error"] = f"{type(e).__name__}: {e}"
            self._say(emit, tm, spoken, "Sorry, something went wrong while answering that. Please try asking again.", speak)
        tm.stages["total_ms"] = round((time.perf_counter() - tm.t_end) * 1000, 1)
        self._log(out)
        emit("done", {"status": out["status"], "timings": tm.stages})
        session.history.append({"q": text, "status": out["status"]})
        return out

    def _turn(self, session, text, tm, emit, speak, out):
        spoken = out["spoken"]
        text = (text or "").strip()
        if not text:
            out["status"] = "empty"
            self._say(emit, tm, spoken, "I didn't catch that. Could you say it again?", speak)
            return
        emit("transcript", {"text": text})
        # 1) the spoken request itself must be safe
        v = guard.check_question(text)
        if not v.allowed:
            return self._refuse(session, out, emit, tm, speak, v.message, v.category, text)

        # 2) correct domain words against real database values
        with Stage(tm, "correction_ms"):
            with self._lock:
                corr = self.vocab.correct(fix_command_words(text))
        out["corrected"], out["hits"] = corr.corrected, [h.to_dict() for h in corr.hits]
        effective = corr.corrected
        pend = session.pending
        forced_source = None
        if pend:
            session.pending = None
            answer = clarify.resolve_answer(corr.corrected, pend.options)
            if pend.kind == "source":
                forced_source = pend.source_options.get(answer) or pend.source_id
            effective = f"{pend.original} ({answer})" if pend.kind != "source" else pend.original
            if pend.kind == "ambiguous_value":
                effective = f"{pend.original} (I mean {answer})"
            v2 = guard.check_question(effective)
            if not v2.allowed:
                return self._refuse(session, out, emit, tm, speak, v2.message, v2.category, text)
            with self._lock:
                corr2 = self.vocab.correct(effective)
            effective, corr = corr2.corrected, corr2
            out["hits"] = [h.to_dict() for h in corr2.hits]
        out["effective"] = effective
        emit("corrected", {"original": text, "corrected": effective, "changes": [h.to_dict() for h in corr.changes]})

        if not self.profiles:
            self._say(emit, tm, spoken, "No data source is connected yet. Connect a database or upload a file first.", speak)
            out["status"] = "no_source"
            return

        # 3) questions about the data itself are answered from the profile, without the model
        if META.search(effective) and not pend:
            return self._meta(out, emit, tm, speak)

        # 4) follow-up?
        prev = session.previous
        follow = bool(prev) and clarify.looks_like_followup(effective, True) and not pend
        out["followup"] = follow

        # 5) source + schema selection
        with Stage(tm, "schema_ms"):
            with self._lock:
                profiles = dict(self.profiles)
            if follow and prev["source_id"] in profiles:
                sid = prev["source_id"]
                forced = schema_select.select(profiles[sid], effective, corr.hits, force_tables=_prev_tables(prev, profiles[sid]))
                ranked = [(sid, forced)]
            else:
                ranked = schema_select.route(profiles, effective, corr.hits)
                named = _named_source(effective, self.registry)
                if forced_source and forced_source in profiles:
                    ranked = [r for r in ranked if r[0] == forced_source] or ranked
                elif named and named in profiles:
                    ranked = [r for r in ranked if r[0] == named] or ranked
        sid, selection = ranked[0]
        source = self.registry.get(sid)
        profile = profiles[sid]
        out["source"] = {"id": sid, "name": source.name, "dialect": source.dialect}
        out["tables"] = [t.name for t in selection.tables]
        emit("routed", {"source": source.name, "dialect": source.dialect, "tables": out["tables"]})

        # 6) cheap clarification rules before spending an LLM call
        if not forced_source and not follow and len(profiles) > 1 and not _named_source(effective, self.registry):
            close = schema_select.ambiguous_sources(ranked)
            if close and (not pend or pend.kind != "source"):
                names = {self.registry.get(c).name: c for c in close}
                return self._ask(session, out, emit, tm, speak,
                                 Pending("source", f"Which data do you mean: {_or_join(list(names))}?", list(names), effective, source_options=names))
        if not (pend and pend.rounds >= self.settings.max_clarify_rounds):
            c = None if pend else clarify.pre_checks(effective, profile, corr.hits, bool(prev), follow)
            if c:
                return self._ask(session, out, emit, tm, speak, Pending(c.kind, c.question, c.options, effective))

        if not self.llm.configured:
            self._say(emit, tm, spoken, "The language model is not configured. Please set an API key and restart.", speak)
            out["status"] = "error"
            out["error"] = "LLM not configured"
            return

        # 7) question -> SQL
        previous = {"question": prev["question"], "sql": prev["sql"]} if follow else None
        with Stage(tm, "llm_sql_ms"):
            nl = nl2sql.generate(self.llm, effective, selection, profile, source.dialect, corr.hits, previous)
        if nl.action == "refuse" and len(selection.tables) < len(profile.tables):
            # 'the data is not available' is often only because schema selection left out a table (e.g. order_items, customers):
            # give the model the whole schema once before accepting the refusal
            wide = schema_select.select(profile, effective, corr.hits, max_tables=12, force_tables=list(profile.tables))
            with Stage(tm, "llm_sql_ms"):
                nl2 = nl2sql.generate(self.llm, effective, wide, profile, source.dialect, corr.hits, previous)
            if nl2.action != "refuse":
                nl, selection = nl2, wide
        if nl.action == "refuse":
            return self._refuse(session, out, emit, tm, speak, nl.reason, "unanswerable", text)
        if nl.action == "clarify":
            rounds = (pend.rounds + 1) if pend else 1
            if rounds > self.settings.max_clarify_rounds:
                nl = _force_sql(self, effective, selection, profile, source, corr, previous)
            else:
                return self._ask(session, out, emit, tm, speak, Pending("llm", nl.question, nl.options, effective, sid, rounds))

        # 8) guard + execute + self-repair
        emit("sql_draft", {"sql": nl.sql})
        t0 = time.perf_counter()
        try:
            ex = repair.execute_with_repair(self.llm, source, profile, selection, effective, corr.hits, previous, nl, self.settings,
                                            lambda k, d=None: emit("repair", d or {}))
        except repair.Refused as r:
            return self._refuse(session, out, emit, tm, speak, r.message, r.category, text, sql=r.sql)
        except repair.NeedsClarification as nc:
            return self._ask(session, out, emit, tm, speak, Pending("llm", nc.question, nc.options, effective, sid, 2))
        except repair.GaveUp as g:
            out["attempts"] = g.attempts
            out["status"] = "failed"
            tm.mark("execute_ms", (time.perf_counter() - t0) * 1000)
            self._say(emit, tm, spoken, "I couldn't get a reliable query for that after several tries. Could you rephrase it, or ask it a bit differently?", speak)
            return
        total = (time.perf_counter() - t0) * 1000
        tm.mark("execute_ms", ex.exec_ms)
        tm.mark("repair_ms", max(0.0, total - ex.exec_ms))
        shown_sql = re.sub(r"\s+LIMIT\s+%d$" % (self.settings.max_rows + 1), "", ex.sql)
        rows, masked = present.mask(ex.cols, ex.rows) if self.settings.mask_pii else (ex.rows, [])
        chart = present.chart_spec(ex.cols, rows, ex.chart, ex.title)
        out.update(status="ok", sql=shown_sql, cols=ex.cols, rows=[list(r) for r in rows[:200]], row_count=len(rows),
                   truncated=ex.truncated, chart=chart, title=ex.title, assumptions=ex.assumptions,
                   attempts=ex.attempts, masked_columns=masked)
        emit("result", {k: out[k] for k in ("sql", "cols", "rows", "row_count", "truncated", "chart", "title", "assumptions", "attempts", "masked_columns")})

        # 9) explanation: headline first (deterministic, fast), insight (model) while the headline is being spoken
        head = present.headline(ex.cols, rows, ex.truncated)
        fut = None
        if self.settings.explain_with_llm and self.llm.configured and len(rows) >= 2:
            fut = self._pool.submit(present.insight, self.llm, effective, head, ex.cols, rows, self.settings.explain_timeout_s)
        self._say(emit, tm, spoken, head, speak)
        t1 = time.perf_counter()
        extra = None
        if fut is not None:
            try:
                extra = fut.result(timeout=self.settings.explain_timeout_s + 1)
            except Exception:  # noqa: BLE001
                extra = None
        tm.mark("explain_ms", (time.perf_counter() - t1) * 1000)
        if extra:
            self._say(emit, tm, spoken, extra, speak)
        if ex.assumptions:
            self._say(emit, tm, spoken, "Assumption: " + "; ".join(a.rstrip(".") for a in ex.assumptions[:2]) + ".", speak)
        if ex.truncated:
            self._say(emit, tm, spoken, f"The result was cut at {self.settings.max_rows} rows.", speak)
        if masked:
            self._say(emit, tm, spoken, "I hid personal details in the table.", speak)
        out["insight"] = extra
        session.previous = {"question": effective, "sql": shown_sql, "source_id": sid, "title": ex.title}

    # ---- helpers --------------------------------------------------------------------------------------------------
    def _refuse(self, session, out, emit, tm, speak, message, category, text, sql=""):
        out.update(status="refused", category=category, refusal=message, blocked_sql=sql)
        session.pending = None
        emit("refused", {"message": message, "category": category})
        self._say(emit, tm, out["spoken"], message, speak)

    def _ask(self, session, out, emit, tm, speak, pending: Pending):
        session.pending = pending
        opts = pending.options
        sentence = pending.question
        if opts and pending.kind != "ambiguous_value":
            sentence += " " + _or_join(opts) + "."
        out.update(status="clarify", clarify={"kind": pending.kind, "question": pending.question, "options": opts})
        emit("clarify", out["clarify"])
        self._say(emit, tm, out["spoken"], sentence, speak)
        return None

    def _meta(self, out, emit, tm, speak):
        parts = []
        for sid, p in self.profiles.items():
            src = self.registry.get(sid)
            names = [t.name for t in sorted(p.tables.values(), key=lambda t: -(t.row_count or 0))][:6]
            parts.append(f"{src.name}, a {src.dialect} database with {len(p.tables)} tables, such as {', '.join(speech_clean(n) for n in names)}")
        msg = ("I'm connected to " + "; and ".join(parts) + ". You can ask about totals, rankings, trends over time, and breakdowns of any of these.")
        out["status"] = "meta"
        self._say(emit, tm, out["spoken"], msg, speak)

    def _log(self, out):
        try:
            rec = {"ts": time.time(), "status": out.get("status"), "heard": out.get("heard"), "effective": out.get("effective"),
                   "source": (out.get("source") or {}).get("id"), "sql": out.get("sql"), "timings": out.get("timings"),
                   "attempts": len(out.get("attempts") or []), "category": out.get("category")}
            with open(self.settings.log_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception:  # noqa: BLE001
            pass


def speech_clean(text: str) -> str:
    return present.speech_text(text)


def _or_join(items) -> str:
    items = [str(i) for i in items]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + ", or " + items[-1]


def _prev_tables(prev, profile) -> list:
    from . import guard as g
    return [t for t in g.tables_in(prev["sql"], profile.dialect) if t in profile.tables]


def _named_source(question: str, registry) -> str | None:
    q = " " + " ".join(schema_select.words(question)) + " "
    for s in registry.all():
        n = " ".join(schema_select.words(s.name))
        if len(n) >= 4 and f" {n} " in q:
            return s.id
    return None


def _force_sql(analyst, question, selection, profile, source, corr, previous):
    """After the clarification budget is spent, make the model commit to a best guess."""
    extra = "The person has already been asked enough questions. Do NOT clarify again: choose the most sensible interpretation and state it in assumptions."
    nl = nl2sql.generate(analyst.llm, question, selection, profile, source.dialect, corr.hits, previous, extra)
    if nl.action != "sql":
        raise LLMError("The model would not commit to a query.")
    return nl