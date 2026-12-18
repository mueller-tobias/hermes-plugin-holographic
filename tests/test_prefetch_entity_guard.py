"""Synthetic German questions about the wrong person and ordinary capitalized nouns."""

import json

import pytest

from hermes_plugin_holographic import HolographicMemoryProvider


@pytest.fixture
def memory(tmp_path, request):
    options = {"db_path": str(tmp_path / "facts.db"), "hrr_dim": 64, "auto_extract": False}
    if getattr(request, "param", True):
        options["prefetch_entity_guard"] = True
    provider = HolographicMemoryProvider(config=options)
    provider.initialize(session_id="test")
    try:
        for name, fact in (("Nalivo", "hat am 14. Mai Geburtstag."), ("Valoki", "backt Sauerteigbrot."),
                           ("Tarevi", "hat einen Hund namens Flocke.")):
            response = provider.handle_tool_call("fact_store", {
                "action": "add", "content": f"{name} {fact}", "entities": [name], "origin": "said",
            })
            assert json.loads(response)["status"] == "added"
        yield provider
    finally:
        provider.shutdown()


@pytest.mark.parametrize("name", ["Valoki", "Zeluno"])
def test_missing_topic_cannot_borrow_another_person(memory, name):
    assert "Nalivo" not in memory.prefetch(f"Wann hat {name} Geburtstag?")
    assert "Tarevi" not in memory.prefetch(f"Wie heißt der Hund von {name}?")
    assert not memory._recall_error
    assert "Nalivo" in memory.prefetch("Wann hat Nalivo Geburtstag?")


def test_comparison_and_ordinary_nouns(memory):
    result = memory.prefetch("Was weißt du über Nalivo und Valoki?")
    assert "Nalivo" in result and "Valoki" in result
    assert "Tarevi" in memory.prefetch("Wer hat einen Hund?")
    assert not memory._recall_error


def test_suppressed_hits_do_not_charge_recall(memory):
    assert memory.prefetch("Wie heißt der Hund von Zeluno?") == ""
    assert memory._last_recall == 0 and not memory._recall_error
    assert "Tarevi" in memory.prefetch("Wie heißt der Hund von Tarevi?")


@pytest.mark.parametrize("memory", [False], indirect=True)
def test_default_prefetch_is_unchanged(memory):
    assert "Nalivo" in memory.prefetch("Wann hat Valoki Geburtstag?")


def test_alias_and_entity_index_failure(memory, monkeypatch):
    result = memory.handle_tool_call("fact_store", {"action": "alias", "entity": "Nalivo", "content": "Navelo"})
    assert "error" not in json.loads(result)
    assert "Nalivo" in memory.prefetch("Wann hat Navelo Geburtstag?")
    assert "Tarevi" not in memory.prefetch("Wie heißt der Hund von Navelo?")

    def unavailable(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(memory._store, "mentioned_entity_ids", unavailable)
    assert memory.prefetch("Wer hat einen Hund?") == ""
    assert memory._recall_error


def test_final_guard_also_checks_reranked_candidates(memory, monkeypatch):
    foreign = next(f for f in memory._store.list_facts(limit=10) if "Nalivo" in f["content"])
    from types import SimpleNamespace
    monkeypatch.setattr(memory, "_rescorer", SimpleNamespace(settings=SimpleNamespace(top_k=5)))
    monkeypatch.setattr(memory, "_unified_stream", lambda *args: ([foreign], {foreign["fact_id"]}))
    assert memory.prefetch("Wann hat Valoki Geburtstag?") == ""
    assert memory._last_recall == 0 and not memory._recall_error
