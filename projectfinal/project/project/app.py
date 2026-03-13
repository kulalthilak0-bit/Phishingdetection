import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import re

app = Flask(__name__)
CORS(app)


# HOME ROUTE
@app.route("/", methods=["GET"])
def home():
    # try serving the frontend page; fall back to JSON if something goes wrong
    try:
        return send_from_directory('fronted', 'index.html')
    except Exception:
        return jsonify({"message": "Flask Phishing & Spam Detection API is running!"})


# Ensure required models are available (auto-train if missing)
from train_email_model import train_and_save as train_email_model

ALERT_THRESHOLD = 0.80
EMAIL_ALERT_THRESHOLD = 0.50
TRUSTED_DOMAIN_OVERRIDE_THRESHOLD = 0.95
TRUSTED_DOMAIN_SUFFIXES = (".edu.in",)


def _extract_from_domain(text: str) -> str:
    if not text:
        return ""
    # Try to parse a "From:" header if present.
    m = re.search(r"(?im)^\s*from:\s.*?@([a-z0-9.-]+\.[a-z]{2,})", text)
    if m:
        return m.group(1).lower()
    # Fallback: first email-like token.
    m = re.search(r"@([a-z0-9.-]+\.[a-z]{2,})", text, re.I)
    return m.group(1).lower() if m else ""


def _is_trusted_domain(domain: str) -> bool:
    return bool(domain) and domain.endswith(TRUSTED_DOMAIN_SUFFIXES)


def _load_email_model():
    model_path = "email_model.pkl"
    vec_path = "vectorizer.pkl"
    data_paths = [
        "ham emails.csv",
        "phishing emailss.csv",
        "ham_dataset_500.csv",
        "spamResults (3).csv",
    ]

    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        train_email_model()
    else:
        model_mtime = min(os.path.getmtime(model_path), os.path.getmtime(vec_path))
        data_mtime = max(
            (os.path.getmtime(p) for p in data_paths if os.path.exists(p)),
            default=0,
        )
        if data_mtime > model_mtime:
            train_email_model()

    model = joblib.load(model_path)
    vec = joblib.load(vec_path)

    # Retrain if the stored model is missing expected classes.
    classes = getattr(model, "classes_", None)
    class_list = list(classes) if classes is not None else []
    if len(class_list) == 0 or not ({"ham", "spam"} & set(class_list)):
        train_email_model()
        model = joblib.load(model_path)
        vec = joblib.load(vec_path)

    return model, vec

# The URL model is expected to be pre-trained; if missing, the server will still start but URL prediction will fail.
try:
    url_model = joblib.load("url_model.pkl")
except FileNotFoundError:
    url_model = None

email_model, vectorizer = _load_email_model()

# HAM/SPAM model – train on startup if missing
from ham_classifier import train_and_save as train_ham_model, predict_text as predict_ham, explain_text as explain_ham
if not os.path.exists("ham_model.pkl") or not os.path.exists("ham_vectorizer.pkl"):
    train_ham_model()
ham_model = joblib.load("ham_model.pkl")
ham_vec = joblib.load("ham_vectorizer.pkl")


# EMAIL DETECTION
@app.route("/predict-email", methods=["POST"])
def predict_email():
    data = request.json
    text = data.get("text", "")
    raw_text = text.strip()
    # If user only provides an email address or too little text, we can't classify accurately.
    if len(raw_text) < 30 and re.fullmatch(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", raw_text, re.I):
        return jsonify({
            "error": "Provide the full email content (subject + body), not just the email address."
        }), 400

    vector = vectorizer.transform([text])
    prediction = email_model.predict(vector)[0]
    proba_vals = email_model.predict_proba(vector)[0]

    classes = list(email_model.classes_)
    try:
        pred_idx = classes.index(prediction)
        confidence = float(proba_vals[pred_idx])
    except ValueError:
        confidence = float(max(proba_vals))

    # Use spam/phishing probability for alerting if available.
    spam_prob = None
    for bad_label in ("spam", "phishing"):
        if bad_label in classes:
            spam_prob = float(proba_vals[classes.index(bad_label)])
            break
    if spam_prob is None:
        spam_prob = confidence

    # generate a simple explanation using coefficients
    # load vectorizer and model again so we can call helper logic
    # (could also compute inline; this is fine for clarity)
    # binary logistic reg gives one coefficient vector
    coeffs = email_model.coef_[0]
    features = vectorizer.get_feature_names_out()
    scores = vector.toarray()[0] * coeffs
    top_idx = scores.argsort()[::-1][:3]
    reasons = [features[i] for i in top_idx if scores[i] > 0]
    explanation = (
        f"suspicious words: {', '.join(reasons)}" if reasons else "no strong indicators"
    )

    alert = bool(prediction in ("spam", "phishing") and spam_prob >= EMAIL_ALERT_THRESHOLD)

    # Trusted education domains: reduce false positives unless confidence is extremely high.
    from_domain = _extract_from_domain(text)
    trusted_override_applied = False
    if _is_trusted_domain(from_domain) and spam_prob < TRUSTED_DOMAIN_OVERRIDE_THRESHOLD:
        alert = False
        trusted_override_applied = True

    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "alert": alert,
        "explanation": explanation,
        "spam_probability": spam_prob,
        "alert_threshold": EMAIL_ALERT_THRESHOLD,
        "trusted_domain": from_domain,
        "trusted_override_applied": trusted_override_applied,
    })


# HAM/SPAM DETECTION
@app.route("/predict-ham", methods=["POST"])
def predict_ham_route():
    data = request.json
    text = data.get("text", "")

    vector = ham_vec.transform([text])
    prediction = ham_model.predict(vector)[0]
    proba_vals = ham_model.predict_proba(vector)[0]
    classes = list(ham_model.classes_)
    try:
        pred_idx = classes.index(prediction)
        confidence = float(proba_vals[pred_idx])
    except ValueError:
        confidence = float(max(proba_vals))

    spam_prob = None
    if "spam" in classes:
        spam_prob = float(proba_vals[classes.index("spam")])
    if spam_prob is None:
        spam_prob = confidence

    coeffs = ham_model.coef_[0]
    features = ham_vec.get_feature_names_out()
    scores = vector.toarray()[0] * coeffs
    top_idx = scores.argsort()[::-1][:3]
    reasons = [features[i] for i in top_idx if scores[i] > 0]
    explanation = (
        f"suspicious words: {', '.join(reasons)}" if reasons else "no strong indicators"
    )

    alert = bool(prediction == "spam" and spam_prob >= ALERT_THRESHOLD)

    return jsonify({
        "prediction": prediction,
        "confidence": confidence,
        "alert": alert,
        "explanation": explanation,
    })


# URL FEATURE EXTRACTION
def extract_features(url):
    length = len(url)
    dots = url.count(".")
    has_https = 1 if "https" in url else 0
    return [[length, dots, has_https]]


# URL DETECTION
@app.route("/predict-url", methods=["POST"])
def predict_url():
    if url_model is None:
        return jsonify({"error": "URL model is missing. Please train or provide url_model.pkl."}), 500

    data = request.json
    url = data.get("url", "")
    if not url:
        return jsonify({"error": "No URL provided."}), 400

    features = extract_features(url)
    prediction = url_model.predict(features)[0]
    probability = max(url_model.predict_proba(features)[0])

    alert = True if (prediction == "phishing" and probability >= 0.6) else False

    return jsonify({
        "prediction": prediction,
        "confidence": float(probability),
        "alert": alert
    })


if __name__ == "__main__":
    app.run(debug=True)
