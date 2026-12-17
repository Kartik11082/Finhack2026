# AI Hype Decoded: earnings sentiment and stock returns

A Python pipeline that tests whether FinBERT sentiment from earnings-call transcripts and news headlines improves a price-only model of 5-day post-earnings stock moves, with a React slide deck that presents the results.

**Context:** Finhack 2026 hackathon · **Stack:** Python, pandas, yfinance, finvizfinance, Hugging Face Transformers (ProsusAI/finbert), scikit-learn, React, Vite, Recharts

## Summary

- Price momentum and volume are the usual inputs for predicting how a stock moves after earnings. The team wanted to know whether the language in earnings calls and headlines adds information on top of them.
- Build a dataset of earnings events, score the related text for sentiment, and compare a price-only model against a price-plus-sentiment model under the same settings.
- Collected prices and earnings dates with yfinance, headlines from Finviz (and GDELT in an alternate script), and transcripts from a Kaggle earnings-call dataset. Scored text with FinBERT, trained two Random Forest classifiers with identical hyperparameters, and evaluated both with a 5-fold `TimeSeriesSplit` so no fold trains on future events.
- Trained models are in `models/`. The pipeline writes evaluation outputs to `data/`, and the React deck reads a bundled snapshot from `dashboard/public/data/`.

## Dashboard

Run the deck with the bundled data:

```bash
cd dashboard
npm ci
npm run dev
```

Use **Previous**, **Next**, the arrow keys, or the chapter navigation. The six slides cover the research question, workflow, market inputs, transcript sentiment, model results, and the next test. Results shows grouped bar charts with exact values for average scores and accuracy by test split. The Takeaway slide includes two illustrative market spillover charts.

| Metric | Price only (214 events, 9 stocks) | Price + sentiment (139 events, 6 stocks) |
| --- | ---: | ---: |
| Accuracy | 42.9% | 44.3% |
| F1 | 0.415 | 0.475 |
| ROC-AUC | 0.407 | 0.403 |

These scores come from the [bundled evaluation snapshot](dashboard/public/data/model_comparison.json). The two runs evaluated different earnings events and stocks, so the score differences can reflect both the data and the added text. A matched comparison would use the same events, test dates, and prediction cutoff for both models.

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

## Regenerate model data

Python pipeline (run from the repo root; there is no requirements file, so install the packages the scripts import):

```bash
pip install pandas numpy yfinance finvizfinance transformers torch scikit-learn joblib requests
python 01_collect_prices.py
python 02_collect_sentiment_finviz.py
python 03_build_dataset.py
python 05_collect_transcripts.py
python 04_train_models.py      # or: python fix_everything.py (adds transcript sentiment)
```

To display a new evaluation run, copy the generated dashboard CSV and JSON files from `data/` into `dashboard/public/data/`, then restart the deck.

## Team

- Kartik Karkera
- Zafeer Rangoonwala (Zafeer-R)
