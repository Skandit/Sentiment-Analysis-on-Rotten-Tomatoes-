"""
Download rotten_tomatoes and split it into Dataset1 (training) and Dataset2 (final test).

Dataset2 = the first `test_size` rows after a seeded shuffle; it is never used in training.

Dataset1 = all remaining rows (train.py / fine_tune.py split it 85/15 themselves).

"""
import argparse
import os

from datasets import concatenate_datasets, load_dataset

DATASET_ID = "cornell-movie-review-data/rotten_tomatoes"
SEED = 42
LABEL_NAMES = {0: "NEGATIVE", 1: "POSITIVE"}


def describe(name, df):
    counts = df["label"].value_counts().sort_index()
    balance = ", ".join(
        f"{LABEL_NAMES[label]}={count} ({count / len(df):.1%})"
        for label, count in counts.items()
    )
    print(f"{name}: {len(df)} rows | {balance}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="data")
    parser.add_argument("--test_size", type=int, default=250)
    args = parser.parse_args()

    raw = load_dataset(DATASET_ID)
    full = concatenate_datasets([raw["train"], raw["validation"], raw["test"]])
    full = full.shuffle(seed=SEED)
    print(f"Total sentences: {len(full)}")

    df = full.to_pandas()[["text", "label"]]
    df["label"] = df["label"].astype(int)

    dataset2 = df.iloc[: args.test_size]
    dataset1 = df.iloc[args.test_size :]

    os.makedirs(args.output_dir, exist_ok=True)
    path1 = os.path.join(args.output_dir, "dataset1.csv")
    path2 = os.path.join(args.output_dir, "dataset2.csv")
    dataset1.to_csv(path1, index=False, encoding="utf-8")
    dataset2.to_csv(path2, index=False, encoding="utf-8")

    describe(f"Dataset1 (training) -> {path1}", dataset1)
    describe(f"Dataset2 (test)     -> {path2}", dataset2)

    overlap = set(dataset1["text"]) & set(dataset2["text"])
    print(f"Sentences appearing in both files: {len(overlap)}")


if __name__ == "__main__":
    main()
