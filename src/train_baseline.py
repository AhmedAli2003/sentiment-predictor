# A baseline sentiment analysis model using TF-IDF features and logistic regression.
import json
import re
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from text_preprocess import preprocess_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_CSV = DATA_DIR / "imdb_train.csv"
VAL_CSV   = DATA_DIR / "imdb_val.csv"
TEST_CSV  = DATA_DIR / "imdb_test.csv"

MODEL_PATH   = MODELS_DIR / "tfidf_logreg_neg_char.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# --- Negation-aware preprocessing ---
NEG_CONTRACTION = re.compile(r"n['’]t\b", flags=re.I)          # don't -> do not
CANNOT_VARIANTS = re.compile(r"\b(can\s*not|cannot|can't)\b", flags=re.I)

# word-level TF-IDF captures phrases like "not good"
word_vec = TfidfVectorizer(
    preprocessor=preprocess_text,
    ngram_range=(1, 2),
    max_features=80_000,
    min_df=2,
    lowercase=False,  # already lowercased in preprocessor
)

# character n-grams are robust to typos like "boaring"
char_vec = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=2,
)

features = FeatureUnion([
    ("word", word_vec),
    ("char", char_vec),
])

pipe = Pipeline([
    ("features", features),
    ("clf", LogisticRegression(
        solver="liblinear",
        max_iter=1000,
        C=2.0
    ))
])

def load_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.dropna(subset=["text", "label"]).reset_index(drop=True)

def eval_split(name: str, X, y, model) -> dict:
    pred = model.predict(X)
    acc = accuracy_score(y, pred)
    f1  = f1_score(y, pred)
    print(f"\n=== {name.upper()} ===")
    print(f"Accuracy: {acc:.4f} | F1: {f1:.4f}")
    print(classification_report(y, pred, digits=4))
    return {
        "accuracy": float(acc),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }

def main():
    print("Loading data...")
    train = load_split(TRAIN_CSV)
    val   = load_split(VAL_CSV)
    test  = load_split(TEST_CSV)

    print("Training...")
    pipe.fit(train.text, train.label)

    print("Evaluating...")
    m_train = eval_split("train", train.text, train.label, pipe)
    m_val   = eval_split("val",   val.text,   val.label,   pipe)
    m_test  = eval_split("test",  test.text,  test.label,  pipe)

    print("\nSaving model and metrics...")
    dump(pipe, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump({"train": m_train, "val": m_val, "test": m_test}, f, indent=2)

    print(f"Saved model  -> {MODEL_PATH}")
    print(f"Saved metrics-> {METRICS_PATH}")

if __name__ == "__main__":
    main()
