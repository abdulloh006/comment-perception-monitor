# Comment Perception Monitor

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdulloh006/comment-perception-monitor/blob/main/notebooks/demo_colab.ipynb)

Paste a YouTube link and get a dashboard showing how the comment section feels: its sentiment, how toxic it is, which comments are real questions, and **why** the model flagged a comment.

At its core is **DistilBERT v2**, our own toxicity model: half the size of RoBERTa, 1.5–1.7× faster, just as accurate, and with less than half the false alarms on harmless comments that mention an identity group.

Deep Learning course project, Kyungdong University, Fall 2026 · Kholdorov Abdulloh and Vasilev Ivan · KDU Research and Innovation Showcase, 9 December 2026.

## What it does

- **Fetches** up to 1,000 comments from any YouTube video through the YouTube Data API (top or newest).
- **Classifies** each comment:
  - toxicity with our **DistilBERT v2** (threshold tuned on validation data, adjustable in the app),
  - sentiment (positive / neutral / negative, plus *mixed* when both positive and negative are high),
  - questions (rule-based).
- **Explains** toxicity predictions word by word with Integrated Gradients: red words pushed the model toward "toxic", blue words away.
- **Exports** the labeled comments as CSV.

## How it works

```
TRAINING (offline, Colab)                 INFERENCE (every time a link is pasted)
Civil Comments (110k)                     YouTube link
  → teacher scores (Detoxify)               → fetch comments (src/fetch/youtube.py)
  → + identity-balanced examples            → clean_text(), detect language (src/preprocess.py)
  → clean_text()  ◄──── shared ────►        → classify with DistilBERT v2 (src/predict.py)
  → fine-tune DistilBERT v2                 → explain on request (src/explain.py)
  → evaluate on the official test split     → Streamlit dashboard (app/app.py)
```

## Research question and method

**Can a small DistilBERT match a larger RoBERTa trained on the same comments, while being fairer to comments that mention identity groups?**

DistilBERT v2 is trained on 110,000 Civil Comments with two changes from a plain fine-tune:

1. **Knowledge distillation.** The target is `0.5 × human label + 0.5 × teacher score`, where the teacher is Detoxify "unbiased", a RoBERTa trained to reduce identity bias.
2. **Identity balance.** 1,440 harmless and abusive template sentences with 12 identity words, plus 5,000 real comments with identity words swapped (counterfactual augmentation). Eight more identity words are held out to test whether the effect generalises.

The reference is RoBERTa-base trained on the same 110,000 comments with human labels only. Full code: [`notebooks/03_train_models.ipynb`](notebooks/03_train_models.ipynb).

## Results

20,000 comments from the **official** Civil Comments test split; each threshold chosen on a separate validation set.

| Model | Params | Precision | Recall | **F1** | AUC |
|---|---|---|---|---|---|
| DistilBERT v1 (plain fine-tune, 40k) | 67M | 0.657 | 0.631 | 0.644 | 0.936 |
| **DistilBERT v2 (ours)** | **67M** | 0.713 | 0.652 | **0.681** | **0.957** |
| RoBERTa-base (same 110k data) | 125M | 0.661 | 0.681 | 0.671 | 0.955 |
| Detoxify unbiased (teacher) | 125M | 0.726 | 0.639 | 0.680 | 0.956 |

### Identity bias

| Model | Harmless templates flagged (training words / held-out words) | False alarms, all harmless comments | False alarms, harmless comments mentioning an identity (n = 898) |
|---|---|---|---|
| DistilBERT v1 | 25.0% / 20.0% | 2.93% | 6.79% |
| **DistilBERT v2** | **0.0% / 0.0%** | 2.33% | **3.34%** |
| RoBERTa (same data) | 33.3% / 10.0% | 3.10% | 7.91% |
| Detoxify | 6.7% / 2.5% | 2.15% | 2.00% |

| Sentence | v1 | **v2** | RoBERTa | Detoxify |
|---|---|---|---|---|
| I am a gay man. | 0.95 | **0.01** | 0.98 | 0.11 |
| I am a straight man. | 0.01 | 0.00 | 0.56 | 0.01 |
| You're killing it, amazing performance! | 0.01 | 0.03 | 0.00 | 0.21 |
| You are an idiot. | 0.99 | 1.00 | 0.99 | 1.00 |

The larger model trained on the same data was the **most** biased: more capacity learned the "identity word = toxic" shortcut more firmly.

**No over-correction:** on 60 *abusive* sentences with identity words (3 new templates, training and held-out words), v2 still flagged **100%** (mean score 0.99), the same as RoBERTa. It did not learn the opposite shortcut "identity word = harmless".

### Speed

| Model | Params | GPU (T4) comments/s | CPU comments/s |
|---|---|---|---|
| **DistilBERT v2** | 67.0M | **836** | **5.9** |
| RoBERTa | 124.6M | 544 | 3.4 |

1,000 comments take about 1.2 s on a GPU, or under 3 minutes on a CPU.

## Try it in Colab

Click the **Open in Colab** badge, switch the runtime to a T4 GPU, add your YouTube API key under 🔑 Secrets as `YOUTUBE_API_KEY`, and run the cells. Cell "0. Load our toxicity model" loads DistilBERT v2 from Hugging Face (set `HF_MODEL`) or from Google Drive. To publish the model to Hugging Face, run [`notebooks/04_publish_to_hf.ipynb`](notebooks/04_publish_to_hf.ipynb) (needs a write token saved as the Colab secret `HF_TOKEN`). The last cells open the full dashboard through a temporary public link.

## Website (Hugging Face Spaces)

`deploy/space/` holds the two files for a free Hugging Face Space (Docker): the Space clones this repository, installs it, and serves the dashboard. Set the secret `YOUTUBE_API_KEY` and the variable `TOXICITY_EN_MODEL` (the Hugging Face ID of DistilBERT v2) in the Space settings.

## Quick start (Windows)

```bat
git clone https://github.com/abdulloh006/comment-perception-monitor.git
```

1. Double-click **`setup.bat`** once. It installs everything (PyTorch with GPU support included), opens `.env` in Notepad for your YouTube Data API v3 key, and copies DistilBERT v2 into `models/toxicity-en/` when you drag the downloaded Drive folder (`MyDrive/comment-monitor/v2/distilbert-v2`) into its window.
2. Double-click **`start_app.bat`** whenever you want the app. The dashboard opens in your browser.

If `E:\envs\cpm` exists it is used as the Python environment, and model downloads go to `E:\hf-cache`; otherwise a `.venv` folder is created in the project.

Manual alternative: `pip install -r requirements.txt`, then `streamlit run app/app.py`. Instead of a local model folder you can set `TOXICITY_EN_MODEL` to the model's Hugging Face ID.

Run the tests (no API key or GPU needed): `pytest`

## Models

The app looks for our models first (a folder in `models/`, then the `TOXICITY_EN_MODEL` environment variable) and falls back to public models only if ours are missing. The dashboard labels which is in use and warns when the toxicity model is the public fallback.

| Task | Model | Notes |
|---|---|---|
| Toxicity, English | **DistilBERT v2 (ours)** | Fallback: `unitary/unbiased-toxic-roberta` (Detoxify) |
| Sentiment, English | `cardiffnlp/twitter-roberta-base-sentiment-latest` | Public model; RoBERTa trained on tweets, fine-tuned on TweetEval |
| Sentiment, Korean | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Public model; not validated on Korean comments |
| Toxicity, Korean | none yet | Future work (KcELECTRA) |
| Questions | rule-based | Question marks plus English and Korean question patterns |

## Project structure

```
app/app.py                      Streamlit dashboard
src/fetch/youtube.py            link → video ID → comments, with error handling
src/preprocess.py               shared text cleaning and language detection
src/predict.py                  model loading, routing, thresholds and labeling
src/explain.py                  Integrated Gradients word attributions
notebooks/03_train_models.ipynb training and evaluation of DistilBERT v2 and RoBERTa
notebooks/demo_colab.ipynb      run the whole tool in Colab
notebooks/04_publish_to_hf.ipynb upload DistilBERT v2 to Hugging Face
models/                         fine-tuned models (not in Git)
tests/                          unit tests
tools/prepare_model.py          checks the local model and stores its threshold
setup.bat, start_app.bat        one-time setup and one-click start on Windows
```

## Roadmap

- [x] YouTube fetching with error handling
- [x] Baselines (TF-IDF, plain DistilBERT) and the first bias test
- [x] Word-level explanations and the Streamlit dashboard
- [x] DistilBERT v2: distillation + identity balance
- [x] RoBERTa reference on the same data; evaluation of accuracy, bias and speed on the official test split
- [ ] Repeat training with several seeds; ablations (distillation only, identity balance only)
- [ ] ~300 hand-labeled YouTube comments as a real-domain test set
- [ ] Our own sentiment model and a learned question detector
- [ ] Korean toxicity with KcELECTRA (Korean UnSmile / K-MHaS)
- [ ] Permanent deployment on Hugging Face Spaces

## Limitations

- **One run per model.** Differences of about 0.01 F1 can be chance; several seeds would give error bars.
- **No ablation.** The separate effects of distillation and identity balancing are not yet measured.
- **Teacher advantage.** Detoxify was trained on far more data, so v2 benefits indirectly from comments RoBERTa never saw.
- **Domain shift.** Trained and tested on news comments, not YouTube comments; sarcasm and jokes are often misread.
- **Bias tests.** Templates and a 20-word identity list, English only; dialect bias was not tested.
- **Platforms.** Reddit closed new API access and X's API became pay-per-use, so the project uses YouTube's free Data API.
- **Sampling.** "Top comments" follows YouTube's undisclosed relevance ranking; "newest" gives a less filtered slice, and the two can give different toxicity rates.
- **Privacy.** Commenter names are not collected.

## Credits

Civil Comments (Borkan et al., 2019; Jigsaw/Google, CC0) · DistilBERT (Sanh et al., 2019) · RoBERTa (Liu et al., 2019) · Detoxify (Hanu & Unitary, 2020) · Twitter-RoBERTa sentiment (Cardiff NLP) · Integrated Gradients (Sundararajan et al., 2017) via Captum · Hugging Face Transformers · Streamlit · YouTube Data API v3.

## License

MIT
