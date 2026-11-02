"""Keep offline tests independent of model-config.json and of a running server."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server as s


@pytest.fixture(autouse=True)
def _offline_provider(monkeypatch):
    # With provider "tensorfold", token counts would come from the live server.
    monkeypatch.setattr(s, "PROVIDER", "ollama")
    s._TOKEN_COUNTS.clear()
