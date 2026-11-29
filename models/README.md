# models/

Trained model folders go here. They are ignored by Git because of their size.

| Folder | Task | What to put here | If missing |
|---|---|---|---|
| `toxicity-en/` | English toxicity | **DistilBERT v2**: `MyDrive/comment-monitor/v2/distilbert-v2` from Google Drive | the `TOXICITY_EN_MODEL` Hugging Face ID, then Detoxify (public fallback) |
| `toxicity-ko/` | Korean toxicity | future KcELECTRA model | Korean toxicity is left out |
| `sentiment-en/` | English sentiment | future own model | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| `sentiment-ko/` | Korean sentiment | future own model | `cardiffnlp/twitter-xlm-roberta-base-sentiment` |

A folder is the output of `trainer.save_model(...)` plus `tokenizer.save_pretrained(...)`: `config.json`, the weights and the tokenizer files.

**Decision threshold.** If `config.json` contains `"decision_threshold"`, the app uses it as the default toxicity threshold (DistilBERT v2: 0.55, tuned on validation data). Cell 12 of `notebooks/03_train_models.ipynb` writes it; the demo notebook adds it when copying from Drive.

To change the order or add models, edit `MODEL_CANDIDATES` in `src/predict.py`.
