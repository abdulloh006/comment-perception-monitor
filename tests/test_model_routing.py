"""Model routing tests: no downloads, no GPU."""

import src.predict as P


def test_detoxify_is_the_toxicity_model(monkeypatch, tmp_path):
    folder = tmp_path / "models" / "toxicity-en"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setenv("TOXICITY_EN_MODEL", "someone/distilbert-v2")
    assert P.resolve_model("toxicity", "en") == "unitary/unbiased-toxic-roberta"


def test_local_folder_wins_for_sentiment(monkeypatch, tmp_path):
    folder = tmp_path / "models" / "sentiment-en"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(P, "ROOT", tmp_path)
    assert P.resolve_model("sentiment", "en") == str(folder)


def test_missing_model_gives_none(monkeypatch, tmp_path):
    monkeypatch.setattr(P, "ROOT", tmp_path)
    assert P.resolve_model("toxicity", "ko") is None
