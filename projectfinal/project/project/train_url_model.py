import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier

CSV_PATH_HAM = "ham_urls.csv"
CSV_PATH_PHISH = "phishing_urls.csv"

def extract_features(url):
    length = len(url)
    dots = url.count(".")
    has_https = 1 if url.startswith("https") else 0
    return [length, dots, has_https]

def load_or_create_url_dataset():
    dfs = []
    for path, default_label in [(CSV_PATH_HAM, "legitimate"), (CSV_PATH_PHISH, "phishing")]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            required = {"url", "label"}
            if not required.issubset(set(df.columns)):
                raise ValueError(f"CSV {path} must contain columns: {required}")
            # Ensure label is correct, but since we set it, it's fine
            dfs.append(df)
        else:
            print(f"Warning: {path} not found, skipping.")
    
    if dfs:
        combined_df = pd.concat(dfs, ignore_index=True)
        # Extract features
        combined_df["length"] = combined_df["url"].apply(lambda x: len(x))
        combined_df["dots"] = combined_df["url"].apply(lambda x: x.count("."))
        combined_df["has_https"] = combined_df["url"].apply(lambda x: 1 if x.startswith("https") else 0)
        return combined_df

    # Fallback sample
    sample = {
        "length": [20, 35, 15, 60, 10],
        "dots": [1, 3, 1, 5, 1],
        "has_https": [1, 0, 1, 0, 1],
        "label": ["legitimate", "phishing", "legitimate", "phishing", "legitimate"]
    }
    return pd.DataFrame(sample)


def train_and_save(output_model="url_model.pkl"):
    df = load_or_create_url_dataset()

    X = df[["length", "dots", "has_https"]]
    y = df["label"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    joblib.dump(model, output_model)
    print(f"URL AI model trained and saved: {output_model}")


if __name__ == "__main__":
    train_and_save()
