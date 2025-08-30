# Sentiment Predictor (IMDb)

A simple, production-friendly sentiment analysis project.  
Baseline: **TF-IDF + Logistic Regression** trained on the **IMDb 50k** movie reviews (via 🤗 `datasets`).  
Includes data prep, training, saved model, and an interactive CLI for quick predictions.

---

## Features

- 🎯 Binary sentiment (Positive / Negative) with an **Unsure** band around 0.5  
- 🧹 Negation-aware text preprocessing (handles *isn’t / isnt / don’t / dont / cannot / won’t / aint*)  
- 🧩 Robust features: **word n-grams + character n-grams** (more resilient to typos)  
- 🧪 Reproducible train/val/test split + saved metrics  
- 🛠️ Minimal dependencies (no GPU needed)

---

## Requirements

- **Python:** **3.12.x recommended**  
  > On Windows, some packages release wheels later for Python 3.13—3.12 is the smoothest option.
- OS: Windows / macOS / Linux

### Python packages (installed via `requirements.txt`)
- `pandas`
- `scikit-learn`
- `datasets`
- `pyarrow`  
(Plus transitive dependency `joblib` used to save/load models.)

---

## Project Structure
``` bash
sentiment-predictor/
├─ data/ # generated: CSV splits (train/val/test)
├─ models/ # generated: saved model + metrics
├─ src/
│ ├─ prepare_data.py # downloads IMDb, creates CSVs
│ ├─ train_baseline.py # trains TF-IDF + LogisticRegression, saves model/metrics
│ └─ predict_cli.py # interactive terminal predictions
├─ requirements.txt
└─ README.md
```

## Installation

> If you’re on **Windows**, prefer the **PowerShell** commands.  
> If you’re on **macOS/Linux**, use the **bash/zsh** commands.

### 1) Clone
```bash
git clone https://github.com/<your-username>/sentiment-predictor.git
cd sentiment-predictor
```
### 2) Create & activate a virtual environment
#### Windows (PowerShell)
```bash
# Prefer Python 3.12 on Windows
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

#### macOS / Linux
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -U pip
pip install -r requirements.txt
```

## Usage

### A) Download & prepare the dataset
Pulls the IMDb dataset via 🤗 datasets and writes clean CSVs to `data/`.

```bash
python src/prepare_data.py
```

#### Outputs:
- `data/imdb_train.csv`
- `data/imdb_val.csv`
- `data/imdb_test.csv`

### B) Train the baseline model
Trains TF-IDF + Logistic Regression, evaluates on train/val/test, and saves a model + metrics.

```bash
python src/train_baseline.py
```

#### Outputs:
- `models/tfidf_logreg_neg_char.joblib` – trained pipeline (vectorizer + model)
- `models/metrics.json` – accuracy, F1, confusion matrices for each split

### C) Interactive CLI predictions
Type a sentence and get sentiment + confidence.
There’s a neutral “unsure” band between **0.45–0.55**.

```bash
python src/predict_cli.py
```

#### Example
```
Loaded model: tfidf_logreg_neg_char.joblib
Type a review and press Enter (Ctrl+C to quit).
> The movie was surprisingly good!
Positive (confidence=0.913)

> This isnt good
Negative (confidence=0.714)

> Mixed bag: not terrible, but not great either
Neutral / Unsure (confidence=0.503)
```

## Configuration & Notes

- **Neutral band**: set in `src/predict_cli.py`
```python
NEUTRAL_LOW = 0.45
NEUTRAL_HIGH = 0.55
```

- **Preprocessing**: negation normalization + basic cleanup is part of the training pipeline.
The same function is available at load time to ensure unpickling works consistently.

- **Reproducibility**: the data split uses a fixed random_state=42 in prepare_data.py.

## What’s inside the model?

- **Features**
    - Word TF-IDF (1–2 grams) with negation-aware preprocessor
    - Character TF-IDF (3–5 grams) for typo robustness
- **Classifier**
    - `LogisticRegression` (liblinear) with `C=2.0`, `max_iter=1000`

This classic baseline is strong on IMDb (often ~88–92% accuracy depending on split/tuning).

## Extending the project (optional)
- Hyperparameter tuning: try `C=1.0/3.0`, `ngram_range=(1,3)`, `min_df=5`

- Error analysis: print top false positives/negatives on the validation set

- Web demo: add a minimal Gradio app for a browser UI

- Transformers: add a DistilBERT fine-tune for comparison (requires PyTorch)

## Data Source & Acknowledgments
**Dataset**: IMDb Large Movie Review Dataset (via 🤗 datasets: `load_dataset("imdb")`)
Thanks to Hugging Face for the datasets hub and to the original IMDb dataset authors.

**Libraries**: scikit-learn, pandas, pyarrow, joblib

This repository is intended for **educational/research** use.