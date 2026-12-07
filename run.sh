#!/usr/bin/env bash
# COMP 451 Project 1 - Sentiment Analysis on Rotten Tomatoes
# Runs everything: data preparation -> training/fine-tuning -> pipeline on Dataset2 -> results table.
set -e
cd "$(dirname "$0")"          # always run from the project root

# Use "python" if it exists, otherwise "python3" (override with: PYTHON=... bash run.sh)
if [ -z "$PYTHON" ]; then
  if command -v python >/dev/null 2>&1; then PYTHON=python; else PYTHON=python3; fi
fi
echo "Using: $($PYTHON --version 2>&1)"

mkdir -p data models outputs

echo "=== 0) Preparing data ==="
$PYTHON src/prepare_data.py --output_dir data --test_size 250

echo "=== 1) Training Model1 (BPE tokenizer) ==="
$PYTHON src/train.py \
  --tokenizer_type bpe \
  --dataset_path data/dataset1.csv \
  --model_save_path models/model1 \
  --num_train_epochs 5

echo "=== 2) Training Model2 (char tokenizer) ==="
$PYTHON src/train.py \
  --tokenizer_type char \
  --dataset_path data/dataset1.csv \
  --model_save_path models/model2 \
  --num_train_epochs 30 \
  --batch_size 16 \
  --learning_rate 1e-4

echo "=== 3) Fine-tuning Model3 (distilbert-sst2) ==="
$PYTHON src/fine_tune.py \
  --base_model distilbert-base-uncased-finetuned-sst-2-english \
  --dataset_path data/dataset1.csv \
  --model_save_path models/model3 \
  --num_train_epochs 2

echo "=== 4) Pipeline on Dataset2 ==="
for m in model1 model2 model3; do
  $PYTHON src/pipeline.py \
    --model_load_path models/$m \
    --input_file data/dataset2.csv \
    --output_file outputs/${m}_predictions.json
done

echo "=== 4b) Base distilbert-sst2 (before fine-tuning), for comparison ==="
$PYTHON src/pipeline.py \
  --model_load_path distilbert-base-uncased-finetuned-sst-2-english \
  --input_file data/dataset2.csv \
  --output_file outputs/model3_base_predictions.json

echo "=== 5) Results summary ==="
$PYTHON src/summarize_results.py --outputs_dir outputs
echo "=== Done. Results are in outputs/ ==="
