# AI Sentiment Analyzer

A tool that classifies text (reviews, tweets, comments, support tickets) as positive, negative, or neutral using NLP/ML. Built as an internship project to practice text preprocessing, model training/inference, API design, and basic data visualization.

## Features

- Classify single text inputs or batch upload (CSV)
- Sentiment scores: positive / negative / neutral (+ confidence)
- Dashboard: sentiment distribution, trends over time, word clouds for common terms per sentiment class
- Source-agnostic input: paste text, upload CSV, or pull from a public API (e.g. product reviews dataset)
- Optional: aspect-based sentiment (e.g. "battery life" vs "price" in a single review)

## Tech Stack

| Layer | Suggested choice |
|---|---|
| Model | Pretrained transformer (e.g. `distilbert-base-uncased-finetuned-sst-2-english` via Hugging Face) or classic ML (TF-IDF + Logistic Regression/SVM) for a lighter-weight build |
| Backend | Python (FastAPI/Flask) |
| Frontend | React + Recharts, or Streamlit for a fast MVP |
| Data | CSV upload, or public datasets (IMDB reviews, Amazon reviews, Twitter sentiment140) for training/demo |

## Getting Started

### 1. Install dependencies

**Using a pretrained transformer (recommended for speed/accuracy):**
```bash
pip install transformers torch fastapi uvicorn pandas
```

**Using classic ML (lighter, good for learning the fundamentals):**
```bash
pip install scikit-learn pandas nltk fastapi uvicorn
```

### 2. Basic inference example (Hugging Face pipeline)

```python
from transformers import pipeline

classifier = pipeline("sentiment-analysis")
result = classifier("This internship project is actually pretty fun.")
print(result)
# [{'label': 'POSITIVE', 'score': 0.998}]
```

### 3. Basic training example (classic ML, if building from scratch)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)

model = LogisticRegression()
model.fit(X_train_vec, y_train)
```

## Project Structure

```
ai-sentiment-analyzer/
├── backend/
│   ├── app.py               # API routes (predict, batch-predict)
│   ├── model.py              # model loading / inference wrapper
│   ├── preprocess.py         # text cleaning, tokenization
│   └── train.py               # training script (if using classic ML)
├── frontend/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── components/
│   │   │   ├── TextInput.jsx
│   │   │   ├── ResultCard.jsx
│   │   │   └── SentimentChart.jsx
├── data/
│   └── sample_reviews.csv
├── requirements.txt
└── README.md
```

## Milestones

- [ ] **Week 1** — Set up pretrained model, build `/predict` endpoint for single text input
- [ ] **Week 2** — Add batch prediction (CSV upload), return results as downloadable CSV
- [ ] **Week 3** — Frontend: text input UI, single-result display
- [ ] **Week 4** — Dashboard: sentiment distribution chart, trends over time
- [ ] **Week 5 (stretch)** — Train a custom model on a specific domain (e.g. product reviews) and compare accuracy to the pretrained baseline
- [ ] **Week 6 (stretch)** — Aspect-based sentiment, word clouds, model evaluation report (precision/recall/F1)

## Evaluation Ideas

- Compare pretrained transformer vs. classic ML on the same test set
- Report accuracy, precision, recall, F1-score, and a confusion matrix
- Discuss tradeoffs: latency/cost (transformer) vs. interpretability/speed (TF-IDF + linear model)

## License

MIT — for educational/portfolio use.
