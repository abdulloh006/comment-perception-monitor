"""Model routing tests: no downloads, no GPU."""

import src.predict as P


def test_env_model_is_used_when_no_local_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "ROOT", tmp_path)                       # empty models/ folder
    monkeypatch.setenv("TOXICITY_EN_MODEL", "someone/distilbert-v2")
    assert P.resolve_model("toxicity", "en") == "someone/distilbert-v2"


def test_local_folder_wins_over_env(monkeypatch, tmp_path):
    folder = tmp_path / "models" / "toxicity-en"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setenv("TOXICITY_EN_MODEL", "someone/distilbert-v2")
    assert P.resolve_model("toxicity", "en") == str(folder)


def test_falls_back_to_reference_model(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.delenv("TOXICITY_EN_MODEL", raising=False)
    name = P.resolve_model("toxicity", "en")
    assert name == "unitary/unbiased-toxic-roberta"
    assert P.is_reference_model(name)
    assert not P.is_reference_model("someone/distilbert-v2")
