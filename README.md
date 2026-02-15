# AutoClassify — ML-Powered Auto Parts Taxonomy Classifier

An ML application that automatically classifies auto parts into 13 product categories using text descriptions. Built to demonstrate the taxonomy classification system I designed at NAPA Auto Parts / Equifax, which reduced irrelevant product placements by 25%.

## The Problem

NAPA Auto Parts has ~1.5 million SKUs across 13 main categories (Brakes, Batteries, Filters, Engine Parts, etc.) with subcategories under each. Parts are sometimes miscategorized or belong in multiple categories. Manual classification doesn't scale — an ML-powered classifier with confidence scoring automates the easy cases and routes ambiguous parts to human reviewers.

## How It Works

1. **TF-IDF Vectorization** — Converts part descriptions into numerical features using unigram + bigram text analysis (8,000 features)
2. **XGBoost Classifier** — Multi-class classification across 13 categories with probability outputs
3. **Confidence Scoring** — Each prediction includes confidence scores for ALL categories, enabling threshold-based automation
4. **Multi-Label Detection** — Parts with high confidence in 2+ categories are flagged for human review
5. **Threshold Tuning** — The confidence threshold (default 75%) is a product decision that balances automation vs. accuracy

## Project Structure

```
autoclassify-api/
├── generate_dataset.py    # Generates 10K synthetic auto parts
├── train_model.py         # Trains TF-IDF + XGBoost pipeline
├── app.py                 # Flask API serving predictions
├── requirements.txt       # Python dependencies
├── build.sh              # Render build script
├── render.yaml           # Render deployment config
├── data/
│   └── auto_parts_10k.csv  # Generated dataset
└── models/
    ├── xgb_classifier.pkl    # Trained XGBoost model
    ├── tfidf_vectorizer.pkl  # Fitted TF-IDF vectorizer
    ├── label_encoder.pkl     # Label encoder
    └── model_meta.json       # Accuracy metrics
```

## Local Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Generate the dataset
python generate_dataset.py

# Train the model
python train_model.py

# Run the API
python app.py
```

## API Endpoints

### `POST /predict` — Classify a single part
```json
{
  "text": "Bosch ceramic brake pads for 2022 Toyota Camry, low dust formula",
  "name": "Bosch Brake Pads",
  "brand": "Bosch",
  "sku": "NAP-10001-AB"
}
```

### `POST /predict-batch` — Classify CSV upload (up to 1,000 parts)
Upload a CSV with a `description` column.

### `GET /model-info` — Model accuracy and per-category metrics

### `GET /categories` — List all 13 categories

## Tech Stack

- **ML:** scikit-learn, XGBoost, TF-IDF
- **API:** Flask, Flask-CORS, Gunicorn
- **Frontend:** React, Recharts, Vite
- **Deployment:** Render (API), Vercel (Frontend)

## Built By

**Krishna Damaraju** — Product Manager  
This project demonstrates the ML-based taxonomy classification I led at NAPA Auto Parts / Equifax, where it reduced irrelevant product placements by 25% and cut manual validation cycles by 40%.

[Portfolio](https://krisdam.github.io) · [LinkedIn](https://linkedin.com/in/krisdam) · [GitHub](https://github.com/krisdam)
