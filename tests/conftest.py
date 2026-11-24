import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="vda_test_"))

from analyst.config import load_settings          # noqa: E402
from analyst.pipeline import Analyst              # noqa: E402
from analyst.session import Session               # noqa: E402
from analyst.sources import Registry              # noqa: E402
from tests.fakes import FakeLLM, FakeTTS          # noqa: E402

DEMO = ROOT / "data" / "demo" / "olist_demo.sqlite"
CHINOOK = ROOT / "data" / "test" / "chinook.sqlite"


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def registry(settings):
    return Registry(settings)


@pytest.fixture(scope="session")
def olist(registry):
    return registry.connect(str(DEMO), "olist")


@pytest.fixture(scope="session")
def chinook(registry):
    return registry.connect(str(CHINOOK), "chinook")


@pytest.fixture(scope="session")
def profiles(settings, olist, chinook):
    from analyst.profiler import profile_source
    out = {}
    for s in (olist, chinook):
        s.profile = profile_source(s, settings, use_cache=False)
        out[s.id] = s.profile
    return out


@pytest.fixture()
def make_analyst(settings, registry, olist, chinook, profiles):
    def _make(script=None, default=None, both=True):
        llm = FakeLLM(script or [], default)
        a = Analyst(settings, registry, llm, tts=FakeTTS())
        a.profiles = {k: v for k, v in profiles.items() if both or k == "olist"}
        for k, p in a.profiles.items():
            a.vocab.add_profile(k, p)
        a.vocab.finalize()
        return a, llm, Session("t")
    return _make
