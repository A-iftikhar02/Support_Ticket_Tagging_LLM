# src/train_and_save_baseline.py
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DATA_PATH = "data/tickets_clean.csv"
MODEL_PATH = "models/baseline_tfidf_lr.joblib"

def main():
    df = pd.read_csv(DATA_PATH)

    # Merge rare labels into "Other" to avoid stratify issues and stabilize training
    vc = df["label"].value_counts()
    rare_labels = vc[vc < 2].index.tolist()
    df["label"] = df["label"].replace(rare_labels, "Other")

    X = df["text"].astype(str).values
    y = df["label"].astype(str).values

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, max_features=50000, ngram_range=(1,2))),
        ("lr", LogisticRegression(max_iter=2000))
    ])

    clf.fit(X, y)

    # Save
    import os
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": clf, "classes": clf.named_steps["lr"].classes_}, MODEL_PATH)
    print("Saved:", MODEL_PATH)

if __name__ == "__main__":
    main()
