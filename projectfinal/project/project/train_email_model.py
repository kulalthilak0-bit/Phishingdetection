import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

HAM_PATH = "ham emails.csv"
SPAM_PATH = "phishing emailss.csv"


def _read_csv_safely(path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def _read_lines_safely(path: str) -> pd.DataFrame:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            with open(path, "r", encoding=encoding) as f:
                lines = [ln.strip() for ln in f.readlines()]
            break
        except UnicodeDecodeError:
            continue
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = [ln.strip() for ln in f.readlines()]

    lines = [ln for ln in lines if ln]
    return pd.DataFrame({"text": lines})


def _prepare(df: pd.DataFrame, default_label: str) -> pd.DataFrame:
    """Normalize a raw dataset frame and drop empty rows."""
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


def _load_text_dataset(path: str, label: str) -> pd.DataFrame:
    df = _read_csv_safely(path)

    # If a known text column exists, use it.
    if any(col in df.columns for col in ("text", "Email_Content", "body", "message", "subject", "content")):
        return _prepare(df, label)

    # Fall back to line-based parsing for plain text files.
    df_lines = _read_lines_safely(path)
    return _prepare(df_lines, label)


def load_dataset():
    if not os.path.exists(HAM_PATH) or not os.path.exists(SPAM_PATH):
        raise FileNotFoundError(
            f"Missing dataset(s). Ensure {HAM_PATH} and {SPAM_PATH} exist."
        )

    ham = _load_text_dataset(HAM_PATH, "ham")
    spam = _load_text_dataset(SPAM_PATH, "spam")

    data = pd.concat([ham, spam], ignore_index=True)
    return data


def train_and_save(output_model="email_model.pkl", output_vectorizer="vectorizer.pkl"):
    df = load_dataset()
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

    print(f"Email model trained & saved: {output_model}, {output_vectorizer}")
    print(f"Test accuracy: {accuracy:.4f}")
    print("Classification report:\n", report)


if __name__ == "__main__":
    train_and_save()
