"""Summarize the Dataset2 evaluation results and misclassified reviews."""

import argparse
import json
from pathlib import Path

MODELS = (
    ("model1", "Model1", "BPE"),
    ("model2", "Model2", "Character-level"),
    ("model3", "Model3 (fine-tuned)", "WordPiece"),
)
BASE_MODEL = ("model3_base", "Model3 (SST-2 baseline)", "WordPiece")
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")


def build_summary(results, baseline):
    lines = [
        "# Dataset2 evaluation",
        "",
        "Precision, recall, and F1 are macro-averaged across both sentiment classes.",
        "",
        "| Model | Tokenizer | Accuracy | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    entries = results + ([baseline] if baseline is not None else [])
    for name, tokenizer, result in entries:
        scores = " | ".join(f"{result['metrics'][metric]:.2%}" for metric in METRICS)
        lines.append(f"| {name} | {tokenizer} | {scores} |")

    if baseline is not None:
        _, _, fine_tuned_result = results[-1]
        _, _, baseline_result = baseline
        fine_tuned = fine_tuned_result["metrics"]
        base_metrics = baseline_result["metrics"]
        accuracy_change = 100 * (fine_tuned["accuracy"] - base_metrics["accuracy"])
        f1_change = 100 * (fine_tuned["f1_macro"] - base_metrics["f1_macro"])
        lines.extend([
            "",
            f"After fine-tuning, accuracy changed by **{accuracy_change:+.2f} percentage points** "
            f"and macro F1 changed by **{f1_change:+.2f} percentage points**.",
        ])

    lines.extend(["", "## Misclassified examples", ""])
    for name, _, result in entries:
        lines.extend([f"### {name}", ""])
        errors = [p for p in result["predictions"] if p["gold_label"] != p["predicted_label"]]
        lines.append(f"{len(errors)} of {result['num_samples']} reviews misclassified.")
        for prediction in errors[:3]:
            review = " ".join(prediction["text"].split())
            lines.extend([
                "",
                f"> {review}",
                ">",
                f"> Dataset2 row {prediction['id']} (zero-based) · Gold **{prediction['gold_label']}** "
                f"· Predicted **{prediction['predicted_label']}** ({prediction['score']:.2%})",
            ])
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    def load_result(model):
        stem, name, tokenizer = model
        path = args.outputs_dir / f"{stem}_predictions.json"
        return name, tokenizer, json.loads(path.read_text(encoding="utf-8"))

    try:
        results = [load_result(model) for model in MODELS]
        baseline_file = args.outputs_dir / f"{BASE_MODEL[0]}_predictions.json"
        baseline = load_result(BASE_MODEL) if baseline_file.exists() else None
    except (FileNotFoundError, json.JSONDecodeError) as error:
        parser.error(str(error))

    summary = build_summary(results, baseline)
    summary_path = args.outputs_dir / "results_summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    print(summary.split("\n## Misclassified examples", 1)[0].rstrip())
    print(f"\nSummary and misclassified examples saved to {summary_path}")


if __name__ == "__main__":
    main()
