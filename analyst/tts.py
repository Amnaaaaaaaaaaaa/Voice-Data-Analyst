"""Local text-to-speech: Kokoro (ONNX, CPU). Falls back to 'unavailable' so the UI can use the OS voice instead."""
import re
import time

import numpy as np

MODEL_FILE = "kokoro-v1.0.int8.onnx"
VOICES_FILE = "voices-v1.0.bin"


def split_sentences(text: str) -> list:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def chunk_for_speech(text: str, max_words: int = 9) -> list:
    """Sentences, and long sentences cut at commas, so the first audio can start after synthesising only a short piece."""
    out = []
    for sent in split_sentences(text):
        if len(sent.split()) <= max_words:
            out.append(sent)
            continue
        cur = ""
        for part in re.split(r"(?<=,)\s+", sent):
            cur = (cur + " " + part).strip()
            if len(cur.split()) >= 4:
                out.append(cur)
                cur = ""
        if cur:
            if out and len(cur.split()) < 3:
                out[-1] += " " + cur
            else:
                out.append(cur)
    final = []
    for piece in out:                       # no piece longer than ~10 words: the first audio must start quickly on a slow CPU
        words = piece.split()
        while len(words) > 10:
            cut = next((i for i in range(6, 10) if words[i].lower() in ("and", "with", "followed", "that", "which", "but", "or", "by", "in", "for")), 8)
            final.append(" ".join(words[:cut]))
            words = words[cut:]
        final.append(" ".join(words))
    if final:                               # the very first piece is kept tiny: on a slow CPU Kokoro needs ~1 s of compute per second of audio
        w = final[0].split()
        if len(w) > 6:
            cut = next((i for i in range(3, 6) if w[i].lower() in ("and", "with", "by", "in", "for", "from", "of", "to", "is", "are")), 5)
            final[0:1] = [" ".join(w[:cut]), " ".join(w[cut:])]
    return final


class TTS:
    def __init__(self, settings):
        self.settings = settings
        self.engine = None
        self.error = None

    @property
    def available(self) -> bool:
        return self.engine is not None

    def load(self):
        try:
            from kokoro_onnx import Kokoro
            d = self.settings.models_dir / "kokoro"
            self.engine = Kokoro(str(d / MODEL_FILE), str(d / VOICES_FILE))
            self.error = None
            self.synth("Ready.")          # warm-up: the first call is the slow one
        except Exception as e:  # noqa: BLE001
            self.engine, self.error = None, f"{type(e).__name__}: {e}"
        return self.available

    def synth(self, text: str) -> tuple[np.ndarray, int, float]:
        """Returns (int16 samples, sample rate, milliseconds)."""
        if not self.available:
            raise RuntimeError(f"Speech synthesis is not loaded ({self.error or 'not started'}).")
        t0 = time.perf_counter()
        samples, sr = self.engine.create(text, voice=self.settings.tts_voice, speed=self.settings.tts_speed, lang="en-us")
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
        return pcm, int(sr), (time.perf_counter() - t0) * 1000