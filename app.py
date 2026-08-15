"""
app.py
------
Flask web application for the House Price Prediction System.

The trained pipeline (preprocessing + model) is loaded ONCE at startup
from model/house_price_pipeline.pkl. It is never retrained here.

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import traceback
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

import database

# ---------------------------------------------------------------------------
# App & config
# ---------------------------------------------------------------------------
app = Flask(__name__)
# In production, set a real secret via environment variable — never hard-code it.
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-only-not-secure")

MODEL_PATH = os.path.join("model", "house_price_pipeline.pkl")

FEATURE_LIMITS = {
    "area": (100, 20000),
    "bedrooms": (1, 15),
    "bathrooms": (1, 15),
    "floors": (1, 10),
    "parking": (0, 10),
    "house_age": (0, 150),
}

# ---------------------------------------------------------------------------
# Load model once at startup
# ---------------------------------------------------------------------------
model_bundle = None
model_load_error = None

try:
    model_bundle = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model_load_error = (
        f"Model file not found at '{MODEL_PATH}'. Run 'python train_model.py' first."
    )
except Exception as exc:  # noqa: BLE001 - we want to surface any load error to the UI
    model_load_error = f"Failed to load model: {exc}"

# Make sure the SQLite table exists before the app serves any request.
database.init_db()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def validate_input(data: dict):
    """
    Validate incoming prediction input.
    Returns (cleaned_dict, error_message). error_message is None if valid.
    """
    required_fields = ["area", "bedrooms", "bathrooms", "floors",
                        "parking", "house_age", "location"]

    for field in required_fields:
        if field not in data or str(data[field]).strip() == "":
            return None, f"Missing value for '{field}'."

    try:
        cleaned = {
            "area": float(data["area"]),
            "bedrooms": int(data["bedrooms"]),
            "bathrooms": int(data["bathrooms"]),
            "floors": int(data["floors"]),
            "parking": int(data["parking"]),
            "house_age": int(data["house_age"]),
            "location": str(data["location"]).strip(),
        }
    except (ValueError, TypeError):
        return None, "Area, bedrooms, bathrooms, floors, parking and house age must be numbers."

    for field, (low, high) in FEATURE_LIMITS.items():
        if not (low <= cleaned[field] <= high):
            return None, f"'{field}' must be between {low} and {high}."

    if not cleaned["location"]:
        return None, "Location is required."

    if model_bundle and cleaned["location"] not in model_bundle.get("known_locations", []):
        # Not fatal — the pipeline's OneHotEncoder(handle_unknown='ignore') can
        # still handle it — but we warn so the user understands accuracy may drop.
        cleaned["_unknown_location"] = True

    return cleaned, None


def format_inr(amount: float) -> str:
    """Format a number in the Indian numbering system, e.g. 12,34,567."""
    amount = int(round(amount))
    s = str(amount)
    if len(s) <= 3:
        return s
    last_three = s[-3:]
    rest = s[:-3]
    parts = []
    while len(rest) > 2:
        parts.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        parts.insert(0, rest)
    return ",".join(parts) + "," + last_three


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    locations = model_bundle.get("known_locations", []) if model_bundle else []
    return render_template("index.html", locations=locations, model_error=model_load_error)


@app.route("/predict", methods=["POST"])
def predict():
    if model_bundle is None:
        return jsonify({"success": False, "error": model_load_error or "Model not available."}), 503

    try:
        payload = request.get_json(silent=True) or request.form.to_dict()
        cleaned, error = validate_input(payload)
        if error:
            return jsonify({"success": False, "error": error}), 400

        unknown_location_warning = cleaned.pop("_unknown_location", False)

        pipeline = model_bundle["pipeline"]
        feature_order = model_bundle["feature_order"]

        input_df = pd.DataFrame([{col: cleaned[col] for col in feature_order}])
        predicted_price = float(pipeline.predict(input_df)[0])
        predicted_price = max(predicted_price, 0)

        # Use the saved test-set MAE as a rough +/- range indicator.
        # This is NOT a statistical confidence interval — it is a plain-language
        # error margin so we never falsely imply a probability for a regression model.
        mae = model_bundle.get("metrics", {}).get("MAE", predicted_price * 0.1)
        low_estimate = max(predicted_price - mae, 0)
        high_estimate = predicted_price + mae

        record_id = database.add_prediction(
            area=cleaned["area"], bedrooms=cleaned["bedrooms"],
            bathrooms=cleaned["bathrooms"], floors=cleaned["floors"],
            parking=cleaned["parking"], house_age=cleaned["house_age"],
            location=cleaned["location"], predicted_price=predicted_price,
        )

        return jsonify({
            "success": True,
            "record_id": record_id,
            "predicted_price": round(predicted_price, 2),
            "predicted_price_display": f"₹ {format_inr(predicted_price)}",
            "price_range_display": f"₹ {format_inr(low_estimate)} – ₹ {format_inr(high_estimate)}",
            "model_used": model_bundle.get("model_name"),
            "typical_error_margin": f"± ₹ {format_inr(mae)} (based on test-set MAE, not a probability)",
            "unknown_location_warning": (
                "This location was not in the training data; prediction may be less reliable."
                if unknown_location_warning else None
            ),
        })

    except Exception as exc:  # noqa: BLE001 - surface a clean error instead of a 500 page
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Unexpected server error: {exc}"}), 500


@app.route("/history")
def history():
    search_location = request.args.get("location", "").strip()
    sort_order = request.args.get("sort", "DESC")
    records = database.get_history(search_location=search_location or None, sort_order=sort_order)
    return render_template("history.html", records=records,
                            search_location=search_location, sort_order=sort_order)


@app.route("/history/delete/<int:record_id>", methods=["POST"])
def delete_history_record(record_id):
    deleted = database.delete_prediction(record_id)
    return jsonify({"success": deleted})


@app.route("/history/clear", methods=["POST"])
def clear_history_route():
    database.clear_history()
    return jsonify({"success": True})


@app.route("/dashboard")
def dashboard():
    stats = database.get_dashboard_stats()
    return render_template("dashboard.html", stats=stats)


@app.errorhandler(404)
def not_found(_error):
    return render_template("index.html", locations=model_bundle.get("known_locations", []) if model_bundle else [],
                            model_error=None, not_found=True), 404


if __name__ == "__main__":
    # debug=True is fine for local development only — turn it off in production.
    app.run(debug=True)
