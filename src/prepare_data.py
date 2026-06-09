# A script to prepare the IMDb dataset for training and evaluation.
import os
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT_DIR, exist_ok=True)

def to_df(ds_split):
    # IMDb has fields: "text" (review), "label" (0=neg, 1=pos)
    return pd.DataFrame({"text": ds_split["text"], "label": ds_split["label"]})

def main(random_state: int = 42, val_size: float = 0.1):
    # Load IMDb (25k train, 25k test; binary labels)
    imdb = load_dataset("imdb")  # cached locally by datasets

    # Convert to DataFrames
    df_train = to_df(imdb["train"])   # 25k
    df_test  = to_df(imdb["test"])    # 25k

    # Create validation from train (stratified)
    train_df, val_df = train_test_split(
        df_train,
        test_size=val_size,
        stratify=df_train["label"],
        random_state=random_state
    )

    # Shuffle for good measure
    train_df = train_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    val_df   = val_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
    df_test  = df_test.sample(frac=1, random_state=random_state).reset_index(drop=True)

    # Save CSVs
    train_path = os.path.join(OUT_DIR, "imdb_train.csv")
    val_path   = os.path.join(OUT_DIR, "imdb_val.csv")
    test_path  = os.path.join(OUT_DIR, "imdb_test.csv")

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)

    # Quick report
    def counts(df, name):
        return f"{name}: {len(df)} (pos={sum(df.label==1)}, neg={sum(df.label==0)})"

    print(counts(train_df, "train"))
    print(counts(val_df,   "val"))
    print(counts(df_test,  "test"))
    print(f"Saved:\n  {train_path}\n  {val_path}\n  {test_path}")

if __name__ == "__main__":
    main()
