from __future__ import annotations

import os

import pytest

os.environ.setdefault("LLM_OFFLINE", "1")

from socratic.config import Settings, load_bank, load_graph, load_params  # noqa: E402
from socratic.llm import LLMClient  # noqa: E402
from socratic.tutor import Tutor  # noqa: E402


@pytest.fixture(scope="session")
def settings_base() -> Settings:
    return Settings()


@pytest.fixture(scope="session")
def graph(settings_base):
    return load_graph(settings_base)


@pytest.fixture(scope="session")
def bank(settings_base):
    return load_bank(settings_base)


@pytest.fixture(scope="session")
def params(settings_base, graph):
    return load_params(settings_base, graph)


@pytest.fixture()
def tutor(tmp_path) -> Tutor:
    s = Settings(db_path=str(tmp_path / "tutor.db"), checkpoint_path=":memory:", max_questions=40)
    return Tutor(s, llm=LLMClient(offline=True))


class FakeLLM:
    """Pretends to be online and returns a canned structured response."""

    offline = False
    mode = "fake"

    def __init__(self, response):
        self.response = response
        self.calls = 0

    def structured(self, system, prompt, schema, fallback, effort="medium"):
        self.calls += 1
        if self.response is None:
            return fallback()
        return schema.model_validate(self.response)


@pytest.fixture()
def fake_llm():
    return FakeLLM
