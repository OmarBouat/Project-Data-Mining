from pathlib import Path

import joblib
import numpy as np
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = RESULTS_DIR / "Random_Forest_model.pkl"
SCALER_PATH = RESULTS_DIR / "standard_scaler.pkl"
ENCODER_PATH = RESULTS_DIR / "label_encoder.pkl"

FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

app = Flask(__name__)


# Load trained artifacts once at startup.
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)


def parse_inputs(form_data):
    values = []
    for feature in FEATURE_ORDER:
        raw_value = form_data.get(feature, "").strip()
        if raw_value == "":
            raise ValueError(f"Missing value for '{feature}'.")
        values.append(float(raw_value))
    return np.array([values], dtype=float)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None
    form_values = {feature: "" for feature in FEATURE_ORDER}

    if request.method == "POST":
        for feature in FEATURE_ORDER:
            form_values[feature] = request.form.get(feature, "")

        try:
            features = parse_inputs(request.form)
            scaled_features = scaler.transform(features)
            encoded_prediction = model.predict(scaled_features)[0]
            prediction = label_encoder.inverse_transform([encoded_prediction])[0]
        except ValueError as exc:
            error = str(exc)
        except Exception:
            error = "Prediction failed. Please check your input values and model files."

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        form_values=form_values,
        feature_order=FEATURE_ORDER,
    )


if __name__ == "__main__":
    app.run(debug=True)
