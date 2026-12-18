"""Opt-in entity scoping for current explicit search, using synthetic facts only."""

import json

import pytest

from hermes_plugin_holographic import HolographicMemoryProvider


@pytest.fixture
def memory(tmp_path, request):
    config = {"db_path": str(tmp_path / "facts.db"), "hrr_dim": 64, "auto_extract": False}
    if getattr(request, "param", True):
        config["search_single_entity"] = True
    provider = HolographicMemoryProvider(config=config)
    provider.initialize(session_id="test")
    try:
        for name, item in (("A01", "Quarzmarken"), ("B02", "Jaspismarken")):
            result = provider.handle_tool_call("fact_store", {
                "action": "add", "content": f"{name} sammelt {item}.", "entities": [name], "origin": "said",
            })
            assert json.loads(result)["status"] == "added"
        yield provider
    finally:
        provider.shutdown()


def search(memory, query, limit=5):
    response = json.loads(memory.handle_tool_call("fact_store", {"action": "search", "query": query, "limit": limit}))
    return {row["content"] for row in response["results"]}


BOTH = {"A01 sammelt Quarzmarken.", "B02 sammelt Jaspismarken."}


def test_only_the_named_entity_matches(memory):
    assert search(memory, "Welche Marken sammelt A01?") == {"A01 sammelt Quarzmarken."}
    assert search(memory, "Welche Marken sammelt B02?") == {"B02 sammelt Jaspismarken."}


@pytest.mark.parametrize("query", ["Wer sammelt Marken?", "Welche Marken sammeln A01 und B02?",
                                   "Welche Marken sammelt Z99?"])
def test_other_queries_keep_broad_search(memory, query):
    assert search(memory, query) == BOTH


@pytest.mark.parametrize("memory", [False], indirect=True)
def test_default_is_unchanged(memory):
    assert search(memory, "Welche Marken sammelt A01?") == BOTH


def test_filter_before_limit(memory):
    # The unrelated fact matches the extra lexical term.
    assert search(memory, "A01 sammelt Jaspismarken", limit=1) == {"A01 sammelt Quarzmarken."}


@pytest.mark.parametrize("method", ["by_meaning", "beyond_words"])
def test_semantic_supplements_cannot_reintroduce_another_entity(memory, monkeypatch, method):
    retriever = memory._retriever
    wrong = next(f for f in memory._store.list_facts(limit=10) if "B02" in f["content"])
    monkeypatch.setattr(memory, "_meaning_of", lambda *a, **k: object())
    original = retriever.search

    def lexical(*args, **kwargs):
        return original(*args, **{**kwargs, "meaning": None})

    monkeypatch.setattr(retriever, "search", lexical)
    for name in ("by_meaning", "beyond_words"):
        monkeypatch.setattr(retriever, name, lambda *a, **k: [])
    monkeypatch.setattr(retriever, method, lambda *a, **k: [wrong])
    assert search(memory, "Welche Marken sammelt A01?") == {"A01 sammelt Quarzmarken."}


def test_unlinked_candidates_do_not_fill_an_empty_scope(memory, monkeypatch):
    monkeypatch.setattr(memory._store, "mentioned_entity_ids", lambda text: {999999})
    assert search(memory, "Wer sammelt Marken?") == set()
