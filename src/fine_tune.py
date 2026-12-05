"""Fine-tune the pretrained SST-2 DistilBERT using Dataset1 only."""
import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

LABELS = {0: "NEGATIVE", 1: "POSITIVE"}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", default="data/dataset1.csv")
    parser.add_argument("--model_save_path", default="models/model3")
    parser.add_argument("--base_model", default="distilbert-base-uncased-finetuned-sst-2-english")
    parser.add_argument("--num_train_epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=128)
    args = parser.parse_args()
    if min(args.num_train_epochs, args.batch_size, args.max_length, args.learning_rate) <= 0:
        parser.error("Epochs, batch size, maximum length and learning rate must be positive.")

    set_seed(42)
    dataset = load_dataset("csv", data_files=args.dataset_path)["train"]
    splits = dataset.train_test_split(test_size=0.15, seed=42)
    print("Training samples:", len(splits["train"]))
    print("Validation samples:", len(splits["test"]))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model)
    if model.config.id2label != LABELS or model.config.label2id != {v: k for k, v in LABELS.items()}:
        raise ValueError("Base model must classify 0=NEGATIVE and 1=POSITIVE.")
    if args.max_length > model.config.max_position_embeddings:
        parser.error("Maximum length exceeds the model's positional embedding capacity.")
    tokenizer.model_max_length = args.max_length

    def tokenize(examples):
        return tokenizer(examples["text"], truncation=True, max_length=args.max_length)

    encoded = splits.map(tokenize, batched=True, remove_columns=["text"])
    training_args = TrainingArguments(
        output_dir=args.model_save_path,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=42,
        report_to="none",
        logging_steps=25,
        dataloader_pin_memory=torch.cuda.is_available(),
    )
    print("Device:", training_args.device)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=encoded["train"],
        eval_dataset=encoded["test"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    results = trainer.evaluate()
    trainer.save_model(args.model_save_path)
    tokenizer.save_pretrained(args.model_save_path)

    for checkpoint in Path(args.model_save_path).glob("checkpoint-*"):
        if checkpoint.is_dir():
            shutil.rmtree(checkpoint)

    print("\n=== FINAL VALIDATION RESULTS ===")
    print("Accuracy:", results["eval_accuracy"])
    print("F1 (macro):", results["eval_f1"])
    print("Training time (seconds):", round(elapsed, 2))
    print("Base model:", args.base_model)
    print("Epochs:", args.num_train_epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.learning_rate)
    print("Max length:", args.max_length)
    print("Model saved to:", args.model_save_path)


if __name__ == "__main__":
    main()
