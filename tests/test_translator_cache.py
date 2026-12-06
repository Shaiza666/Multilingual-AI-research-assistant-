"""The translation weights load once per process. No model download."""

from mira.models import _translator, release


def test_translator_is_not_loaded_twice(monkeypatch):
    release("translator")
    calls = {"n": 0}

    def fake_load(model_name: str, n_threads: int):
        calls["n"] += 1
        return (f"tok:{model_name}", f"model:{n_threads}")

    monkeypatch.setattr("mira.models._load_translator", fake_load)
    first = _translator("Helsinki-NLP/opus-mt-en-ur", 2)
    second = _translator("Helsinki-NLP/opus-mt-en-ur", 4)
    other = _translator("Helsinki-NLP/opus-mt-ur-en", 2)
    assert first == ("tok:Helsinki-NLP/opus-mt-en-ur", "model:2")
    assert second is first
    assert other[0] == "tok:Helsinki-NLP/opus-mt-ur-en"
    assert calls["n"] == 2
    release("translator")
