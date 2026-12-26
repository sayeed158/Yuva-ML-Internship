# Flask API for the Week 4 student performance prediction models.

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE / "models"

app = Flask(__name__)

regressor = joblib.load(MODEL_DIR / "score_regressor.joblib")
classifier = joblib.load(MODEL_DIR / "pass_classifier.joblib")
meta = json.loads((MODEL_DIR / "model_metadata.json").read_text())

NUMERIC = ["age", "study_hours_per_day", "attendance_pct"]

# Widen the training range a little, but reject clearly impossible values.
HARD_LIMITS = {
    "age": (15, 60),
    "study_hours_per_day": (0, 16),
    "attendance_pct": (0, 100),
}


def validate(payload):
    """Return (clean_row, errors). Missing fields are errors: the API asks for all five."""
    errors, row = [], {}

    if not isinstance(payload, dict):
        return None, ["Request body must be a JSON object."]

    for col in NUMERIC:
        if payload.get(col) in (None, ""):
            errors.append(f"'{col}' is required.")
            continue

        try:
            value = float(payload[col])
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be a number.")
            continue

        lo, hi = HARD_LIMITS[col]

        if not lo <= value <= hi:
            errors.append(f"'{col}' must be between {lo} and {hi}.")

        row[col] = value

    for col, allowed in [
        ("department", meta["departments"]),
        ("learning_mode", meta["learning_modes"]),
    ]:
        value = payload.get(col)

        if value not in allowed:
            errors.append(f"'{col}' must be one of {allowed}.")

        row[col] = value

    return row, errors


def warnings_for(row):
    """Soft warnings when an input is inside the hard limits but outside what the model saw."""
    notes = []

    for col in NUMERIC:
        lo, hi = meta["numeric_ranges"][col]

        if col in row and not lo <= row[col] <= hi:
            notes.append(
                f"{col}={row[col]} is outside the training range ({lo:g} to {hi:g}); "
                "treat this prediction with extra caution."
            )

    return notes


@app.get("/")
def home():
    return render_template("index.html", meta=meta)


@app.get("/health")
def health():
    return jsonify(status="ok", models_loaded=True)


@app.get("/model-info")
def model_info():
    return jsonify(meta)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    row, errors = validate(payload)

    if errors:
        return jsonify(error="Invalid input", details=errors), 400

    frame = pd.DataFrame([row])[meta["features"]]

    score = float(regressor.predict(frame)[0])
    score = max(0.0, min(100.0, score))  # Scores live on a 0-100 scale.

    prob_pass = float(classifier.predict_proba(frame)[0][1])

    return jsonify(
        predicted_final_score=round(score, 1),
        pass_probability=round(prob_pass, 3),
        predicted_result="Pass" if prob_pass >= 0.5 else "Not pass",
        pass_mark=meta["pass_mark"],
        warnings=warnings_for(row),
        note=(
            "Educational model trained on a small synthetic dataset. "
            "Do not use it to make real decisions about students."
        ),
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
