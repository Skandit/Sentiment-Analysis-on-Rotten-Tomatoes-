import argparse
import time
import shutil
from pathlib import Path

import numpy as np
import torch

from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

from transformers import (
    BertConfig,
    BertForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro")
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_path", default="data/dataset1.csv")
    parser.add_argument("--model_save_path", default=None)
    parser.add_argument("--tokenizer_type", choices=["bpe", "char"], default="bpe")
    parser.add_argument("--num_train_epochs", type=int, default=None, help="Default: 5 for BPE, 30 for characters")
    parser.add_argument("--batch_size", type=int, default=None, help="Default: 32 for BPE, 16 for characters")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=None)

    args = parser.parse_args()

    if args.num_train_epochs is None:
        args.num_train_epochs = 5 if args.tokenizer_type == "bpe" else 30

    if args.batch_size is None:
        args.batch_size = 32 if args.tokenizer_type == "bpe" else 16

    if args.max_length is None:
        args.max_length = 128 if args.tokenizer_type == "bpe" else 256

    if args.model_save_path is None:
        args.model_save_path = (
            "models/model1" if args.tokenizer_type == "bpe"
            else "models/model2"
        )

    set_seed(42)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print("Device:", device)

    dataset = load_dataset(
        "csv",
        data_files=args.dataset_path
    )["train"]

    splits = dataset.train_test_split(
        test_size=0.15,
        seed=42
    )

    train_dataset = splits["train"]
    val_dataset = splits["test"]

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))

    if args.tokenizer_type == "bpe":
        from tokenizer_utils import build_bpe_tokenizer

        tokenizer = build_bpe_tokenizer(
            train_dataset["text"],
            max_length=args.max_length
        )
    else:
        from tokenizer_utils import build_char_tokenizer

        tokenizer = build_char_tokenizer(
            train_dataset["text"],
            max_length=args.max_length
        )

    print("Vocabulary size:", len(tokenizer))

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=args.max_length
        )

    train_encoded = train_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    val_encoded = val_dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=1024,
        max_position_embeddings=512,
        num_labels=2,
        pad_token_id=tokenizer.pad_token_id,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1}
    )

    model = BertForSequenceClassification(config)

    print("Parameters:", model.num_parameters())

    training_args = TrainingArguments(
        output_dir=args.model_save_path,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=25,
        seed=42,
        report_to="none",
        dataloader_pin_memory=(device == "cuda")
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_encoded,
        eval_dataset=val_encoded,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics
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
    print("F1:", results["eval_f1"])
    print("Training time (seconds):", round(elapsed, 2))
    print("Tokenizer:", args.tokenizer_type)
    print("Epochs:", args.num_train_epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.learning_rate)
    print("Max length:", args.max_length)
    print("Model saved to:", args.model_save_path)


if __name__ == "__main__":
    main()
