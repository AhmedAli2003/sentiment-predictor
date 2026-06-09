# A simple command-line interface to load the trained model and predict sentiment for user input.
from pathlib import Path
from joblib import load
import re

# ---- add the same preprocessor that was used during training ----
NEG_CONTRACTION = re.compile(r"n['’]t\b", flags=re.I)          # don't -> do not
CANNOT_VARIANTS = re.compile(r"\b(can\s*not|cannot|can't)\b", flags=re.I)


MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "tfidf_logreg_neg_char.joblib"
NEUTRAL_LOW  = 0.45
NEUTRAL_HIGH = 0.55

def main():
    pipe = load(MODEL_PATH)
    print("Loaded model:", MODEL_PATH.name)
    print("Type a review and press Enter (Ctrl+C to quit).")
    while True:
        try:
            txt = input("> ").strip()
            if not txt:
                continue
            proba_pos = float(pipe.predict_proba([txt])[0][1])  # P(positive)
            if NEUTRAL_LOW <= proba_pos <= NEUTRAL_HIGH:
                print(f"Neutral / Unsure (confidence={proba_pos:.3f})\n")
            else:
                label = "Positive" if proba_pos >= 0.5 else "Negative"
                print(f"{label} (confidence={proba_pos:.3f})\n")
        except KeyboardInterrupt:
            print("\nBye!")
            break

if __name__ == "__main__":
    main()
