"""Settings, read from environment variables so nothing is hard-coded to one machine."""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:                                   # optional: read settings from a .env file next to the code
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def _f(name, default, cast=str):
    v = os.environ.get(name)
    return cast(v) if v not in (None, "") else default


@dataclass
class Settings:
    # --- LLM (API allowed by the brief; local Ollama also works) ----------------
    llm_provider: str = field(default_factory=lambda: _f("LLM_PROVIDER", "anthropic"))  # anthropic | openai | ollama
    llm_model: str = field(default_factory=lambda: _f("LLM_MODEL", ""))
    llm_base_url: str = field(default_factory=lambda: _f("LLM_BASE_URL", ""))
    llm_api_key: str = field(default_factory=lambda: _f("LLM_API_KEY", "") or _f("ANTHROPIC_API_KEY", "") or _f("OPENAI_API_KEY", ""))
    llm_timeout_s: float = field(default_factory=lambda: _f("LLM_TIMEOUT_S", 60.0, float))
    # --- local speech --------------------------------------------------------------
    asr_model: str = field(default_factory=lambda: _f("ASR_MODEL", "base.en"))
    asr_beam_size: int = field(default_factory=lambda: _f("ASR_BEAM_SIZE", 1, int))
    asr_prompt_bias: bool = field(default_factory=lambda: _f("ASR_PROMPT_BIAS", "1") == "1")
    tts_voice: str = field(default_factory=lambda: _f("TTS_VOICE", "af_heart"))
    tts_speed: float = field(default_factory=lambda: _f("TTS_SPEED", 1.05, float))
    models_dir: Path = field(default_factory=lambda: Path(_f("MODELS_DIR", str(ROOT / "models"))))
    # --- query execution / safety ---------------------------------------------------
    query_timeout_s: float = field(default_factory=lambda: _f("QUERY_TIMEOUT_S", 15.0, float))
    max_rows: int = field(default_factory=lambda: _f("MAX_ROWS", 1000, int))
    max_repair_attempts: int = field(default_factory=lambda: _f("MAX_REPAIR_ATTEMPTS", 3, int))
    max_clarify_rounds: int = field(default_factory=lambda: _f("MAX_CLARIFY_ROUNDS", 2, int))
    explain_with_llm: bool = field(default_factory=lambda: _f("EXPLAIN_WITH_LLM", "1") == "1")
    explain_timeout_s: float = field(default_factory=lambda: _f("EXPLAIN_TIMEOUT_S", 8.0, float))
    mask_pii: bool = field(default_factory=lambda: _f("MASK_PII", "1") == "1")
    # --- profiling -----------------------------------------------------------------
    profile_budget_s: float = field(default_factory=lambda: _f("PROFILE_BUDGET_S", 120.0, float))
    value_index_max_per_column: int = field(default_factory=lambda: _f("VALUE_INDEX_MAX", 50000, int))
    # --- paths -----------------------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_f("DATA_DIR", str(ROOT / "data"))))

    @property
    def upload_dir(self) -> Path:
        p = self.data_dir / "uploads"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def cache_dir(self) -> Path:
        p = self.data_dir / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def log_dir(self) -> Path:
        p = self.data_dir / "logs"
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_settings() -> Settings:
    return Settings()
