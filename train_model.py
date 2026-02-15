"""
AutoClassify — Model Training Pipeline (v2)
Trains a TF-IDF + XGBoost classifier for auto parts taxonomy classification.

IMPORTANT: Only uses 'description' field for features.
The 'name' and 'sub_category' fields contain the answer — using them is data leakage.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# ============================================================
# CONFIG
# ============================================================

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "auto_parts_10k.csv")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

CATEGORIES = [
    "Brakes", "Batteries & Electrical", "Filters", "Engine Parts",
    "Suspension & Steering", "Exhaust", "Cooling System",
    "Transmission & Drivetrain", "Lighting", "Body & Trim",
    "Fuel System", "HVAC & Climate", "Accessories & Hardware"
]


def load_data():
    """Load and prepare the dataset."""
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"  Loaded {len(df)} parts")
    print(f"  Categories: {df['primary_category'].nunique()}")
    print(f"  Multi-label: {df['is_multi_label'].sum()}")
    if "noise_type" in df.columns:
        print(f"\n  Noise distribution:")
        for ntype, count in df["noise_type"].value_counts().items():
            print(f"    {ntype}: {count} ({count/len(df)*100:.1f}%)")
    return df


def create_features(df):
    """
    ONLY use the description field for classification.

    DO NOT include name, sub_category, or brand — these contain
    the category label and create data leakage.

    In production at NAPA, the model would receive raw supplier
    descriptions, not pre-labeled names.
    """
    df["text_features"] = df["description"].fillna("")
    return df


def train_model(df):
    """Train TF-IDF + XGBoost classifier."""
    print("\n--- Training Pipeline ---")

    # Prepare features — ONLY description
    df = create_features(df)
    X_text = df["text_features"]
    y = df["primary_category"]

    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"  Classes: {list(label_encoder.classes_)}")

    # Train/test split
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"  Train size: {len(X_train_text)}")
    print(f"  Test size: {len(X_test_text)}")
    print(f"\n  NOTE: Using ONLY description field (no name/subcategory leakage)")

    # TF-IDF Vectorization
    print("\n  Fitting TF-IDF vectorizer...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.90,
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
    )
    X_train = tfidf.fit_transform(X_train_text)
    X_test = tfidf.transform(X_test_text)
    print(f"  Vocabulary size: {len(tfidf.vocabulary_)}")

    # XGBoost Classifier
    print("\n  Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        objective="multi:softprob",
        num_class=len(CATEGORIES),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        reg_alpha=0.1,
        reg_lambda=1.0,
        min_child_weight=3,
    )
    model.fit(X_train, y_train)

    # Evaluation
    print("\n--- Model Evaluation ---")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

    # Cross-validation
    print("\n  Running 5-fold cross-validation...")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Classification report
    print("\n  Classification Report:")
    target_names = label_encoder.classes_
    report = classification_report(y_test, y_pred, target_names=target_names)
    print(report)

    # Per noise-type accuracy (if available)
    if "noise_type" in df.columns:
        print("\n  Accuracy by Noise Type:")
        test_indices = X_test_text.index
        test_df = df.loc[test_indices]
        test_df = test_df.copy()
        test_df["predicted"] = label_encoder.inverse_transform(y_pred)
        test_df["correct"] = test_df["predicted"] == test_df["primary_category"]
        for ntype in test_df["noise_type"].unique():
            subset = test_df[test_df["noise_type"] == ntype]
            acc = subset["correct"].mean()
            print(f"    {ntype}: {acc:.1%} ({len(subset)} parts)")

    report_dict = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
    return model, tfidf, label_encoder, report_dict


def save_artifacts(model, tfidf, label_encoder, metrics):
    """Save trained model, vectorizer, and label encoder."""
    print("\n--- Saving Artifacts ---")

    joblib.dump(model, os.path.join(MODEL_DIR, "xgb_classifier.pkl"))
    print("  Saved: models/xgb_classifier.pkl")

    joblib.dump(tfidf, os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    print("  Saved: models/tfidf_vectorizer.pkl")

    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    print("  Saved: models/label_encoder.pkl")

    meta = {
        "categories": list(label_encoder.classes_),
        "n_features": len(tfidf.vocabulary_),
        "accuracy": metrics["accuracy"],
        "per_category": {
            cat: {
                "precision": round(metrics[cat]["precision"], 4),
                "recall": round(metrics[cat]["recall"], 4),
                "f1": round(metrics[cat]["f1-score"], 4),
                "support": metrics[cat]["support"],
            }
            for cat in label_encoder.classes_
        }
    }

    with open(os.path.join(MODEL_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("  Saved: models/model_meta.json")
    print("\n✓ All artifacts saved to models/ directory")


def test_predictions(model, tfidf, label_encoder):
    """Run sample predictions to verify the model works."""
    print("\n--- Sample Predictions ---")

    test_parts = [
        # Good descriptions (should classify well)
        ("Bosch ceramic brake pads for 2022 Toyota Camry, low dust formula with hardware kit", "Brakes"),
        ("Denso iridium spark plug for 2021 Honda Civic 2.0L, pre-gapped fine-wire electrode", "Batteries & Electrical"),
        ("Monroe gas-charged strut assembly for 2020 Ford Explorer, complete with spring and mount", "Suspension & Steering"),
        # Abbreviated
        ("WIX synth oil fltr 2023 Silverado 5.3L V8 99% eff", "Filters"),
        # Supplier garbage
        ("DORMAN|EXHAUST MANIFOLD GASKET|FORD|F-150|2021|3.5L EB|NEW", "Exhaust"),
        # Vague
        ("Valvoline automotive part. Professional quality.", "Unknown"),
        # Part number only
        ("BOS-48271-JK", "Unknown"),
        # Cross-category confuser
        ("Gates belt tensioner with pump included. Works with existing valve setup.", "Engine Parts"),
    ]

    for part_desc, expected in test_parts:
        X = tfidf.transform([part_desc])
        probabilities = model.predict_proba(X)[0]
        top_indices = probabilities.argsort()[-3:][::-1]
        top_cats = [(label_encoder.classes_[i], probabilities[i]) for i in top_indices]

        primary = top_cats[0]
        is_multi = top_cats[1][1] > 0.20

        print(f"\n  Input: \"{part_desc[:65]}...\"")
        print(f"  Expected: {expected}")
        print(f"  Predicted: {primary[0]} ({primary[1]*100:.1f}%)")
        if is_multi:
            print(f"  ⚠ Multi-label: {top_cats[1][0]} ({top_cats[1][1]*100:.1f}%)")
        print(f"  Top 3: {', '.join(f'{c} ({p*100:.1f}%)' for c, p in top_cats)}")


def main():
    print("=" * 60)
    print("AutoClassify — Model Training Pipeline v2")
    print("(Description-only features, no data leakage)")
    print("=" * 60)

    df = load_data()
    model, tfidf, label_encoder, metrics = train_model(df)
    save_artifacts(model, tfidf, label_encoder, metrics)
    test_predictions(model, tfidf, label_encoder)

    print("\n" + "=" * 60)
    print("Training complete! Model ready for deployment.")
    print("=" * 60)


if __name__ == "__main__":
    main()
