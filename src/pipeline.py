"""Evaluate a sentiment classifier on a labeled CSV and save its predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import pipeline, set_seed

LABEL_NAMES = {0: "NEGATIVE", 1: "POSITIVE"}
LABEL_IDS = {name: label for label, name in LABEL_NAMES.items()}


def evaluate(gold_ids, predicted_ids):
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_ids, predicted_ids, labels=list(LABEL_NAMES), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(gold_ids, predicted_ids)),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f)}
            for name, p, r, f in zip(LABEL_NAMES.values(), precision, recall, f1)
        },
        "confusion_matrix": confusion_matrix(
            gold_ids, predicted_ids, labels=list(LABEL_NAMES)
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_load_path", default="models/model1")
    parser.add_argument("--input_file", default="data/dataset2.csv")
    parser.add_argument("--output_file", type=Path, default=Path("outputs/model1_predictions.json"))
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")

    dataset = pd.read_csv(args.input_file, dtype={"text": str}, keep_default_na=False)
    if set(dataset.columns) != {"text", "label"} or dataset.empty:
        parser.error("The input CSV must contain text and label columns and at least one sample")
    if not dataset["label"].isin(LABEL_NAMES).all():
        parser.error("The label column must contain only 0 (NEGATIVE) and 1 (POSITIVE)")

    texts = dataset["text"].tolist()
    gold_ids = dataset["label"].astype(int).tolist()
    set_seed(42)
    classifier = pipeline(
        "text-classification",
        model=args.model_load_path,
        tokenizer=args.model_load_path,
        device=0 if torch.cuda.is_available() else -1,
    )
    label2id = classifier.model.config.label2id
    if label2id != LABEL_IDS:
        raise ValueError(f"Expected model label2id {LABEL_IDS}, got {label2id}")

    predictions = classifier(texts, batch_size=args.batch_size, truncation=True)
    predicted_ids = [label2id[prediction["label"]] for prediction in predictions]
    metrics = evaluate(gold_ids, predicted_ids)
    result = {
        "model_path": args.model_load_path,
        "test_file": args.input_file,
        "num_samples": len(texts),
        "metrics": metrics,
        "predictions": [
            {
                "id": index,
                "text": text,
                "gold_label": LABEL_NAMES[gold_id],
                "predicted_label": prediction["label"],
                "score": float(prediction["score"]),
            }
            for index, (text, gold_id, prediction) in enumerate(zip(texts, gold_ids, predictions))
        ],
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"\n{args.model_load_path} on {args.input_file} ({len(texts)} samples)")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"{'Average / class':<16} {'Precision':>9} {'Recall':>9} {'F1':>9}")
    print(
        f"{'Macro':<16} {metrics['precision_macro']:9.4f} "
        f"{metrics['recall_macro']:9.4f} {metrics['f1_macro']:9.4f}"
    )
    for name, scores in metrics["per_class"].items():
        print(f"{name:<16} {scores['precision']:9.4f} {scores['recall']:9.4f} {scores['f1']:9.4f}")
    print("Confusion matrix (rows: gold, columns: predicted, order: NEGATIVE, POSITIVE):")
    for row in metrics["confusion_matrix"]:
        print(row)
    print(f"Predictions saved to {args.output_file}")


if __name__ == "__main__":
    main()
