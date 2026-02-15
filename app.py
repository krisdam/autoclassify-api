"""
AutoClassify — Flask API
Serves ML predictions for auto parts classification.
Endpoints:
  POST /predict        — Classify a single part
  POST /predict-batch  — Classify multiple parts via CSV upload
  GET  /health         — Health check
  GET  /categories     — List all categories
  GET  /model-info     — Model metadata and accuracy metrics
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import json
import os
import numpy as np
import csv
import io

app = Flask(__name__)
CORS(app)

# ============================================================
# LOAD MODEL ARTIFACTS
# ============================================================

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

print("Loading model artifacts...")
model = joblib.load(os.path.join(MODEL_DIR, "xgb_classifier.pkl"))
tfidf = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))

with open(os.path.join(MODEL_DIR, "model_meta.json"), "r") as f:
    model_meta = json.load(f)

print(f"Model loaded. Categories: {len(model_meta['categories'])}, Accuracy: {model_meta['accuracy']:.2%}")

# Multi-label rules (parts that legitimately belong in multiple categories)
MULTI_LABEL_THRESHOLD = 0.20  # Secondary category must have >20% confidence


def classify_part(text):
    """Classify a single part description. Returns all category probabilities."""
    X = tfidf.transform([text])
    probabilities = model.predict_proba(X)[0]

    # Build full results
    all_scores = {}
    for i, cat in enumerate(label_encoder.classes_):
        all_scores[cat] = round(float(probabilities[i]), 4)

    # Sort by confidence
    sorted_scores = sorted(all_scores.items(), key=lambda x: -x[1])
    primary = sorted_scores[0]
    secondary = sorted_scores[1]

    is_multi_label = secondary[1] > MULTI_LABEL_THRESHOLD

    return {
        "primary_category": primary[0],
        "primary_confidence": primary[1],
        "secondary_category": secondary[0],
        "secondary_confidence": secondary[1],
        "is_multi_label": is_multi_label,
        "all_scores": all_scores,
        "top_5": [{"category": cat, "confidence": score} for cat, score in sorted_scores[:5]],
    }


# ============================================================
# ROUTES
# ============================================================

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "model": "xgb_classifier", "categories": len(model_meta["categories"])})


@app.route("/categories", methods=["GET"])
def categories():
    return jsonify({"categories": model_meta["categories"]})


@app.route("/model-info", methods=["GET"])
def model_info():
    return jsonify(model_meta)


@app.route("/predict", methods=["POST"])
def predict():
    """Classify a single part.

    Request body:
    {
        "text": "Bosch ceramic brake pads for 2022 Toyota Camry",
        "name": "Bosch Brake Pads",          // optional
        "brand": "Bosch",                     // optional
        "sku": "NAP-10001-AB"                 // optional, passed through
    }
    """
    data = request.get_json()

    if not data or "text" not in data:
        return jsonify({"error": "Missing 'text' field in request body"}), 400

    # Combine available text fields for better classification
    text_parts = [data.get("text", "")]
    if data.get("name"):
        text_parts.append(data["name"])
    if data.get("brand"):
        text_parts.append(data["brand"])

    combined_text = " ".join(text_parts)
    result = classify_part(combined_text)

    # Pass through any extra fields
    if data.get("sku"):
        result["sku"] = data["sku"]
    if data.get("name"):
        result["name"] = data["name"]

    return jsonify(result)


@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    """Classify multiple parts via CSV upload.

    Expects a CSV file with at least a 'description' column.
    Optional columns: 'sku', 'name', 'brand'

    Returns JSON array of predictions.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Send a CSV file with key 'file'"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"error": "File must be a .csv"}), 400

    # Parse CSV
    stream = io.StringIO(file.stream.read().decode("utf-8"))
    reader = csv.DictReader(stream)

    results = []
    for i, row in enumerate(reader):
        if i >= 1000:  # Limit batch size
            break

        # Find the description column (flexible naming)
        text = (
            row.get("description") or row.get("Description") or
            row.get("text") or row.get("Text") or
            row.get("part_description") or ""
        )

        if not text.strip():
            continue

        # Combine with other fields if available
        name = row.get("name") or row.get("Name") or ""
        brand = row.get("brand") or row.get("Brand") or ""
        sku = row.get("sku") or row.get("SKU") or ""

        combined = f"{text} {name} {brand}".strip()
        result = classify_part(combined)
        result["sku"] = sku
        result["name"] = name or text[:50]
        result["input_text"] = text[:100]

        # Remove full scores from batch to keep response size manageable
        del result["all_scores"]

        results.append(result)

    # Summary stats
    total = len(results)
    auto_classified = sum(1 for r in results if r["primary_confidence"] >= 0.75)
    multi_label = sum(1 for r in results if r["is_multi_label"])

    return jsonify({
        "total": total,
        "auto_classified": auto_classified,
        "needs_review": total - auto_classified,
        "multi_label": multi_label,
        "results": results,
    })


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
