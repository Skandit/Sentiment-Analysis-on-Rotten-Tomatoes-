# Sentiment Analysis on Rotten Tomatoes (COMP 451 – Project 1)

Binary sentiment classification (NEGATIVE / POSITIVE) on the
[rotten_tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes)
movie review dataset (10,662 sentences), comparing three transformer models:

| Model  | Description                                                        | Tokenizer             |
|--------|--------------------------------------------------------------------|-----------------------|
| Model1 | Small BERT (4 layers, hidden 256) trained **from scratch**         | BPE (subword), 8k vocab |
| Model2 | Same small BERT trained **from scratch**                           | Character-level       |
| Model3 | `distilbert-base-uncased-finetuned-sst-2-english`, **fine-tuned**  | Pretrained WordPiece  |

## Requirements

- Python 3.9 – 3.12
- Internet access on the first run (downloads the dataset and the pretrained DistilBERT)
- A GPU is optional; everything also runs on CPU (Apple Silicon MPS is used automatically)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
```

## Run everything

```bash
bash run.sh
```

`run.sh` runs these steps in order:

1. `src/prepare_data.py` – downloads the dataset, shuffles it (seed 42) and writes
   `data/dataset1.csv` (10,412 training sentences) and `data/dataset2.csv` (250 held-out test sentences).
2. `src/train.py --tokenizer_type bpe` – trains Model1 → `models/model1/`
3. `src/train.py --tokenizer_type char` – trains Model2 → `models/model2/`
4. `src/fine_tune.py` – fine-tunes Model3 → `models/model3/`
5. `src/pipeline.py` – runs each model on Dataset2 with the Hugging Face `pipeline` API
   → `outputs/model{1,2,3}_predictions.json` (plus the un-fine-tuned base model for comparison)
6. `src/summarize_results.py` – builds `outputs/results_summary.md`

The training scripts split Dataset1 into 85% train / 15% validation (seed 42).
Dataset2 is never used for training.

## Running steps individually

```bash
python src/prepare_data.py --output_dir data --test_size 250

python src/train.py --tokenizer_type bpe  --dataset_path data/dataset1.csv --model_save_path models/model1 --num_train_epochs 5
python src/train.py --tokenizer_type char --dataset_path data/dataset1.csv --model_save_path models/model2 --num_train_epochs 30 --batch_size 16 --learning_rate 1e-4
python src/fine_tune.py --base_model distilbert-base-uncased-finetuned-sst-2-english \
  --dataset_path data/dataset1.csv --model_save_path models/model3 --num_train_epochs 2

python src/pipeline.py --model_load_path models/model1 --input_file data/dataset2.csv --output_file outputs/model1_predictions.json
python src/summarize_results.py --outputs_dir outputs
```

Every script also runs with no arguments. `train.py` defaults to BPE (5 epochs, batch size 32); selecting `--tokenizer_type char` defaults to 30 epochs, batch size 16, learning rate 1e-4 and max length 256. Explicit command-line arguments override these defaults. Training runtime depends on hardware.

## Outputs

- `outputs/modelN_predictions.json` – metrics (accuracy, macro and per-class precision/recall/F1,
  confusion matrix) and every prediction on Dataset2
- `outputs/results_summary.md` – comparison table of the three models

## Project layout

```
run.sh              runs the whole project
requirements.txt
src/
  prepare_data.py   dataset download + Dataset1/Dataset2 split
  tokenizer_utils.py BPE and character tokenizers
  train.py          Model1 / Model2 training from scratch
  fine_tune.py      Model3 fine-tuning
  pipeline.py       inference + evaluation on Dataset2
  summarize_results.py
data/               dataset1.csv, dataset2.csv
models/             saved models (created by run.sh, not in git)
outputs/            predictions + results
```
