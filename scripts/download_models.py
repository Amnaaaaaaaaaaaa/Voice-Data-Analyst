"""Download the two local speech models (one time, ~330 MB total).  python scripts/download_models.py
 - Whisper base.en (faster-whisper / CTranslate2) from Hugging Face
 - Kokoro-82M int8 (ONNX) + voices from GitHub releases
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from analyst.config import load_settings   # noqa: E402

KOKORO = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
FILES = ["kokoro-v1.0.int8.onnx", "voices-v1.0.bin"]


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"  have {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total, got = int(r.headers.get("Content-Length", 0)), 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total:
                print(f"\r    {got * 100 // total}%", end="", flush=True)
    tmp.rename(dest)
    print()


def main():
    s = load_settings()
    print("Kokoro text-to-speech")
    for f in FILES:
        fetch(KOKORO + f, s.models_dir / "kokoro" / f)
    print(f"Whisper speech recognition ({s.asr_model})")
    from faster_whisper import WhisperModel
    WhisperModel(s.asr_model, device="cpu", compute_type="int8", download_root=str(s.models_dir / "whisper"))
    print("Done. Models are in", s.models_dir)


if __name__ == "__main__":
    main()
