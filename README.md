# AI Hype Decoded: earnings sentiment and stock returns
A Python pipeline that tests whether FinBERT sentiment from earnings-call transcripts and news headlines improves a price-only model of 5-day post-earnings stock moves, with a React slide deck that presents the results.

**Context:** Finhack 2026 hackathon · **Stack:** Python, pandas, yfinance, finvizfinance, Hugging Face Transformers (ProsusAI/finbert), scikit-learn, React, Vite, Recharts

## Summary
- Price momentum and volume are the usual inputs for predicting how a stock moves after earnings. The team wanted to know whether the language in earnings calls and headlines adds information on top of them.
- Build a dataset of earnings events, score the related text for sentiment, and compare a price-only model against a price-plus-sentiment model under the same settings.
- Collected prices and earnings dates with yfinance, headlines from Finviz (and GDELT in an alternate script), and transcripts from a Kaggle earnings-call dataset. Scored text with FinBERT, trained two Random Forest classifiers with identical hyperparameters, and evaluated both with a 5-fold `TimeSeriesSplit` so no fold trains on future events.
- Trained models in `models/`, evaluation output in `data/` (per-fold accuracy, accuracy/F1/ROC-AUC, feature importances), and a six-slide React deck in `dashboard/` that reads those files.

## How it works
- `01_collect_prices.py` finds earnings dates for each ticker and computes 7-day momentum, 7-day volatility, a 3-day volume spike and the SPY 7-day return. The label is 1 if the price is higher 5 trading days after earnings.
- `02_collect_sentiment_finviz.py` scores cached Finviz headlines with FinBERT and produces a sentiment score, buzz score (headline count), sentiment slope and polarity.
- `05_collect_transcripts.py` matches each earnings date to a transcript file by calendar quarter, keeps the last 40% of long transcripts (where the analyst Q&A usually sits), and averages FinBERT scores over up to ten 2,000-character chunks.
- `03_build_dataset.py` joins the features into a baseline dataset and an enhanced dataset. `04_train_models.py` trains both models, saves them, and writes the JSON the dashboard reads.
- `fix_everything.py` reruns the sentiment, enhanced dataset, training and JSON steps in one pass, adding transcript sentiment as a feature.

```
yfinance prices -> price features --------------------------+
Finviz headlines -> FinBERT -> headline sentiment ----------+-> baseline / enhanced datasets -> Random Forest x2 -> JSON -> React deck
Kaggle transcripts -> Q&A section -> FinBERT -> transcript -+
```

## Layout
```
01_collect_prices.py ... 05_collect_transcripts.py   numbered pipeline steps
02_collect_sentiment.py      fetch Finviz headlines and score them
GDELT.py                     alternate headline source (GDELT)
fix_everything.py            one-pass rebuild of sentiment, datasets, models and JSON
cache/finviz, cache/gdelt    cached headline responses per ticker
data/                        raw and model-ready CSVs, evaluation JSON, diagram images
data/archive/                Kaggle earnings-call transcript dataset (about 1,200 text files per folder, large)
models/                      saved Random Forest models and scalers (.pkl)
dashboard/                   React + Vite slide deck; reads dashboard/public/data/
```

## Run it
Python pipeline (run from the repo root; there is no requirements file, so install the packages the scripts import):
```bash
pip install pandas numpy yfinance finvizfinance transformers torch scikit-learn joblib requests
python 01_collect_prices.py
python 02_collect_sentiment_finviz.py
python 03_build_dataset.py
python 05_collect_transcripts.py
python 04_train_models.py      # or: python fix_everything.py (adds transcript sentiment)
```
Copy the CSV and JSON outputs from `data/` into `dashboard/public/data/`, then start the deck:
```bash
cd dashboard
npm install
npm run dev        # http://localhost:5173, arrow keys move between slides
```

## Team
- Kartik Karkera
- Zafeer Rangoonwala (Zafeer-R)
