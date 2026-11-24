"""FastAPI app: REST for data sources + a WebSocket that carries audio in and results/audio out."""
import asyncio
import base64
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .asr import ASR
from .config import ROOT, load_settings
from .llm import LLM
from .pipeline import Analyst
from .session import Session
from .sources import Registry, SourceError
from .tts import TTS

FRONT = ROOT / "frontend"


class ConnectBody(BaseModel):
    spec: str
    name: str | None = None


class AskBody(BaseModel):
    text: str
    session: str | None = None
    speak: bool = False


def create_app(settings=None, llm=None, asr=None, tts=None, registry=None, load_models: bool = True, default_sources: bool = True) -> FastAPI:
    settings = settings or load_settings()
    registry = registry or Registry(settings)
    llm = llm or LLM(settings)
    asr = asr if asr is not None else ASR(settings)
    tts = tts if tts is not None else TTS(settings)
    analyst = Analyst(settings, registry, llm, asr, tts)
    app = FastAPI(title="Voice Data Analyst")
    app.state.analyst, app.state.registry, app.state.settings = analyst, registry, settings
    sessions: dict[str, Session] = {}
    errors: dict[str, str] = {}

    def attach_bg(src):
        def run():
            try:
                analyst.attach(src)
            except Exception as e:  # noqa: BLE001
                errors[src.id] = f"{type(e).__name__}: {e}"
        threading.Thread(target=run, daemon=True).start()

    @app.on_event("startup")
    def startup():
        if load_models:
            threading.Thread(target=lambda: (asr.load() if hasattr(asr, "load") else None), daemon=True).start()
            threading.Thread(target=lambda: (tts.load() if hasattr(tts, "load") else None), daemon=True).start()
        if default_sources:
            specs = [s for s in os.environ.get("DEFAULT_SOURCES", "").split(";") if s.strip()]
            if not specs:
                for cand in ("data/olist.sqlite", "data/demo/olist_demo.sqlite"):
                    if (ROOT / cand).exists():
                        specs = [str(ROOT / cand)]
                        break
            for spec in specs:
                try:
                    attach_bg(registry.connect(spec.strip()))
                except SourceError as e:
                    errors[spec] = str(e)

    # ---- REST -----------------------------------------------------------------------------------------------
    def src_json(s):
        p = s.profile
        return {"id": s.id, "name": s.name, "dialect": s.dialect, "display": s.display, "kind": s.kind, "state": s.profiling,
                "error": errors.get(s.id), "summary": p.summary() if p else None}

    @app.get("/api/status")
    def status():
        return {"llm": {"configured": llm.configured, "model": llm.describe()},
                "asr": {"ready": bool(getattr(asr, "available", False)), "model": settings.asr_model, "error": getattr(asr, "error", None)},
                "tts": {"ready": bool(getattr(tts, "available", False)), "voice": settings.tts_voice, "error": getattr(tts, "error", None)},
                "sources": [src_json(s) for s in registry.all()], "errors": errors}

    @app.post("/api/sources")
    def connect(body: ConnectBody):
        try:
            src = registry.connect(body.spec, body.name)
        except SourceError as e:
            raise HTTPException(400, str(e)) from e
        attach_bg(src)
        return src_json(src)

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...), name: str = Form("")):
        tmp = Path(tempfile.mkdtemp(prefix="up_"))
        paths = []
        try:
            for f in files:
                p = tmp / Path(f.filename or "data.csv").name
                with open(p, "wb") as out:
                    shutil.copyfileobj(f.file, out)
                paths.append(p)
            try:
                src = await asyncio.to_thread(registry.upload, paths, name.strip() or Path(paths[0]).stem)
            except Exception as e:  # noqa: BLE001
                raise HTTPException(400, f"Could not read the file(s): {e}") from e
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        attach_bg(src)
        return src_json(src)

    @app.delete("/api/sources/{sid}")
    def remove(sid: str):
        if sid not in registry.sources:
            raise HTTPException(404, "unknown source")
        analyst.detach(sid)
        return {"ok": True}

    @app.get("/api/sources/{sid}/schema")
    def schema(sid: str):
        if sid not in registry.sources or sid not in analyst.profiles:
            raise HTTPException(404, "source not ready")
        p = analyst.profiles[sid]
        return {"anchor": p.anchor, "tables": [{"name": t.name, "rows": t.row_count, "fks": [{"cols": f.cols, "to": f"{f.ref_table}.{','.join(f.ref_cols)}", "inferred": f.inferred} for f in t.fks],
                                               "columns": [{"name": c.name, "kind": c.kind, "pk": c.is_pk, "pii": c.pii} for c in t.columns]} for t in p.tables.values()]}

    @app.post("/api/ask")
    async def ask(body: AskBody):
        sess = sessions.setdefault(body.session or "rest", Session(body.session or "rest"))
        res = await asyncio.to_thread(analyst.process, sess, body.text, speak=body.speak)
        res.pop("hits", None)
        return JSONResponse(json.loads(json.dumps(res, default=str)))

    @app.get("/api/metrics")
    def metrics():
        path = settings.log_dir / "metrics.jsonl"
        rows = []
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines()[-500:]:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        stages = ["asr_ms", "correction_ms", "schema_ms", "llm_sql_ms", "repair_ms", "execute_ms", "explain_ms", "tts_ms", "time_to_first_audio_ms", "total_ms"]
        agg = {}
        for st in stages:
            vals = sorted(r["timings"][st] for r in rows if r.get("timings") and st in r["timings"])
            if vals:
                agg[st] = {"n": len(vals), "median": vals[len(vals) // 2], "p90": vals[min(len(vals) - 1, int(len(vals) * 0.9))], "max": vals[-1]}
        return {"stages": agg, "turns": len(rows), "recent": rows[-20:]}

    # ---- WebSocket ----------------------------------------------------------------------------------------------------
    @app.websocket("/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        sid = uuid.uuid4().hex[:8]
        sess = Session(sid)
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        buf = bytearray()
        busy = {"v": False}

        def emit(kind, data=None):
            data = dict(data or {})
            if kind == "audio":
                data["pcm"] = base64.b64encode(data["pcm"]).decode()
            loop.call_soon_threadsafe(out_q.put_nowait, {"type": kind, **data})

        async def pump():
            while True:
                msg = await out_q.get()
                await sock.send_text(json.dumps(msg, default=str))

        pump_task = asyncio.create_task(pump())

        async def run_turn(text=None, pcm=None, t_end=None):
            busy["v"] = True
            try:
                asr_ms = 0.0
                if pcm is not None:
                    if not getattr(asr, "available", False):
                        emit("error", {"message": "Speech recognition is still loading or missing. You can type your question instead."})
                        return
                    emit("status", {"stage": "transcribing"})
                    text, asr_ms = await asyncio.to_thread(asr.transcribe, bytes(pcm))
                emit("status", {"stage": "thinking"})
                res = await asyncio.to_thread(analyst.process, sess, text, t_end=t_end or time.perf_counter(), asr_ms=asr_ms, emit=emit)
                emit("turn_done", {"status": res["status"], "awaiting": res["status"] == "clarify"})
            finally:
                busy["v"] = False

        try:
            while True:
                m = await sock.receive()
                if m.get("type") == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    if len(buf) < 16000 * 2 * 40:       # cap one utterance at 40 s
                        buf.extend(m["bytes"])
                    continue
                if m.get("text") is None:
                    continue
                msg = json.loads(m["text"])
                t = msg.get("type")
                if t == "end":
                    t_end = time.perf_counter()
                    pcm, buf = bytes(buf), bytearray()
                    if len(pcm) < 16000 * 2 * 0.25:
                        emit("error", {"message": "That was too short. Please try again."})
                    elif not busy["v"]:
                        asyncio.create_task(run_turn(pcm=pcm, t_end=t_end))
                elif t == "text" and not busy["v"]:
                    asyncio.create_task(run_turn(text=str(msg.get("text", "")), t_end=time.perf_counter()))
                elif t == "reset":
                    sess.reset()
                    buf = bytearray()
                    emit("reset", {})
                elif t == "discard":
                    buf = bytearray()
        except WebSocketDisconnect:
            pass
        finally:
            pump_task.cancel()

    @app.get("/favicon.ico")
    def favicon():
        from fastapi import Response
        return Response(status_code=204)

    @app.get("/")
    def index():
        return FileResponse(FRONT / "index.html")

    app.mount("/vendor", StaticFiles(directory=FRONT / "vendor"), name="vendor")
    app.mount("/static", StaticFiles(directory=FRONT), name="static")
    return app


def main():
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"\n  Voice Data Analyst -> http://{host}:{port}\n")
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
