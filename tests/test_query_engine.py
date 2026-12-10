"""query_engine only needs rag.store's query(); stub the module so the
tests don't load sentence-transformers or FAISS."""
import sys
import types

import pytest


@pytest.fixture()
def engine(monkeypatch):
    fake_store = types.ModuleType("rag.store")
    fake_store.results = []
    fake_store.query = lambda text, k=3: fake_store.results[:k]
    monkeypatch.setitem(sys.modules, "rag.store", fake_store)
    sys.modules.pop("rag.query_engine", None)
    import rag

    monkeypatch.setattr(rag, "store", fake_store, raising=False)
    import rag.query_engine as qe

    yield qe, fake_store
    sys.modules.pop("rag.query_engine", None)


def test_answers_with_most_relevant_description(engine):
    qe, store = engine
    store.results = ["A red car is approaching on the left.", "A clear footpath."]
    assert qe.answer("what is on my left?") == "A red car is approaching on the left."


def test_says_so_when_nothing_has_been_observed_yet(engine):
    qe, store = engine
    store.results = []
    assert "don't have any recent scene information" in qe.answer("anything ahead?")
