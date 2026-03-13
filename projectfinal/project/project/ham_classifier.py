import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

# Use the provided datasets in this workspace by default.
HAM_PATH = "ham emails.csv"
SPAM_CANDIDATES = (
    "phishing emailss.csv",
    "SpamAssasin.csv",
    "PhishingEmailData.csv",
    "spamResults (3).csv",
    "spamResults (1).csv",
)


def _read_csv_safely(path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    # final attempt lets pandas raise the original parse error details
    return pd.read_csv(path)


def _prepare(df: pd.DataFrame, default_label: str) -> pd.DataFrame:
    """Normalize a raw dataset frame and drop empty rows.

    - renames common text columns to ``text``
    - adds ``label`` column if missing
    - removes rows where ``text`` is missing or blank
    """
    if "text" not in df.columns:
        for cand in ("Email_Content", "body", "message", "subject", "content"):
            if cand in df.columns:
                df = df.rename(columns={cand: "text"})
                break

    if "text" not in df.columns:
        raise ValueError("dataframe must contain a text column")

    if "label" in df.columns:
        df["label"] = df["label"].astype(str).str.strip().str.lower()
    else:
        df["label"] = default_label

    df = df.dropna(subset=["text"])
    df = df[df["text"].astype(str).str.strip() != ""]
    return df[["text", "label"]]


def _find_spam_path(spam_candidates=SPAM_CANDIDATES):
    for path in spam_candidates:
        if os.path.exists(path):
            return path
    return None


def load_or_create_dataset(ham_path=HAM_PATH, spam_candidates=SPAM_CANDIDATES) -> pd.DataFrame:
    spam_path = _find_spam_path(spam_candidates)

    if os.path.exists(ham_path) and spam_path:
        h = _prepare(_read_csv_safely(ham_path), "ham")
        s = _prepare(_read_csv_safely(spam_path), "spam")
        return pd.concat([h, s], ignore_index=True)

    if os.path.exists(ham_path):
        return _prepare(_read_csv_safely(ham_path), "ham")
    if spam_path:
        return _prepare(_read_csv_safely(spam_path), "spam")

    # Fallback tiny dataset when neither CSV is present
    sample = {
        "text": [
            "Hey, are we still on for lunch tomorrow?",
            "Free money!!! Claim your prize now",
            "Please find attached the minutes from yesterday's meeting",
            "WIN a brand new car just by clicking this link!",
        ],
        "label": ["ham", "spam", "ham", "spam"],
    }
    return pd.DataFrame(sample)


def train_and_save(output_model="ham_model.pkl", output_vectorizer="ham_vectorizer.pkl"):
    df = load_or_create_dataset()
    label_count = df["label"].nunique()
    if label_count < 2:
        raise ValueError(
            "Training requires at least 2 classes, but found only "
            f"{label_count}: {sorted(df['label'].unique().tolist())}. "
            "Ensure both ham and spam datasets are available."
        )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X = vectorizer.fit_transform(df["text"].astype(str))
    y = df["label"]

    try:
        stratify_val = None
        if len(y.unique()) > 1 and len(y) >= len(y.unique()) * 2:
            stratify_val = y
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify_val
        )
    except ValueError:
        print("Dataset too small for split; using full data for evaluation.")
        X_train = X_test = X
        y_train = y_test = y

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = metrics.accuracy_score(y_test, y_pred)
    report = metrics.classification_report(y_test, y_pred, zero_division=0)

    joblib.dump(model, output_model)
    joblib.dump(vectorizer, output_vectorizer)

    print(f"Ham/spam model trained & saved: {output_model}, {output_vectorizer}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("Classification report:\n", report)


def predict_text(text: str, model_path="ham_model.pkl", vec_path="ham_vectorizer.pkl") -> str:
    """Return the predicted label for ``text`` ("ham" or "spam")."""
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        train_and_save()
    model = joblib.load(model_path)
    vec = joblib.load(vec_path)
    X = vec.transform([text])
    return model.predict(X)[0]


def explain_text(text: str, model_path="ham_model.pkl", vec_path="ham_vectorizer.pkl", top_n: int = 3) -> str:
    """Provide a brief explanation listing top contributing words."""
    if not os.path.exists(model_path) or not os.path.exists(vec_path):
        train_and_save()
    model = joblib.load(model_path)
    vec = joblib.load(vec_path)

    X = vec.transform([text])
    coeffs = model.coef_[0]
    feature_names = vec.get_feature_names_out()
    scores = X.toarray()[0] * coeffs
    idx = scores.argsort()[::-1][:top_n]
    reasons = [feature_names[i] for i in idx if scores[i] > 0]
    return f"suspicious words: {', '.join(reasons)}" if reasons else "no strong indicators"


if __name__ == "__main__":
    train_and_save()
