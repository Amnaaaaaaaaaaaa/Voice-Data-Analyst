"""Local speech recognition: faster-whisper on CPU, biased toward words that really exist in the connected databases."""
import time

import numpy as np

from .present import speech_text


def bias_prompt(vocab, max_chars: int = 420) -> str:
    """Whisper's initial_prompt nudges decoding toward these spellings (names of cities, categories, statuses ...)."""
    vocab.finalize()
    cat, other = [], []
    for n, entries in vocab.by_norm.items():
        tot = sum(e[4] for e in entries)
        raw = speech_text(entries[0][3])
        if not (2 < len(raw) <= 28):
            continue
        (cat if any(e[5] for e in entries) else other).append((tot, raw))
    cat.sort(reverse=True)
    other.sort(reverse=True)
    words, seen, size = [], set(), 0
    for _, raw in cat[:60] + other[:60]:
        k = raw.lower()
        if k in seen:
            continue
        seen.add(k)
        if size + len(raw) + 2 > max_chars:
            break
        words.append(raw)
        size += len(raw) + 2
    schema = ", ".join(sorted(w for w in vocab.schema_words if len(w) > 3 and not w.endswith("s"))[:25])
    return f"Business data questions about {schema}. Names: " + ", ".join(words) + "." if words else ""


class ASR:
    def __init__(self, settings):
        self.settings = settings
        self.model = None
        self.error = None
        self.prompt = ""

    @property
    def available(self) -> bool:
        return self.model is not None

    def load(self):
        try:
            from faster_whisper import WhisperModel
            self.model = WhisperModel(self.settings.asr_model, device="cpu", compute_type="int8",
                                      download_root=str(self.settings.models_dir / "whisper"), cpu_threads=0)
            self.error = None
        except Exception as e:  # noqa: BLE001
            self.model, self.error = None, f"{type(e).__name__}: {e}"
        return self.available

    def set_prompt(self, vocab):
        self.prompt = bias_prompt(vocab) if self.settings.asr_prompt_bias else ""

    def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> tuple[str, float]:
        """pcm16: little-endian int16 mono. Returns (text, milliseconds)."""
        if not self.available:
            raise RuntimeError(f"Speech recognition is not loaded ({self.error or 'not started'}).")
        t0 = time.perf_counter()
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        if sample_rate != 16000 and len(audio):
            idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sample_rate))
            audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
        segs, _info = self.model.transcribe(
            audio, language="en", beam_size=self.settings.asr_beam_size, temperature=0.0,
            condition_on_previous_text=False, initial_prompt=self.prompt or None, vad_filter=False,
            no_speech_threshold=0.6)
        text = " ".join(s.text.strip() for s in segs).strip()
        return text, (time.perf_counter() - t0) * 1000
