# Code Comment Generator

This project takes a Python function and tries to write a short description of what it does. For example, a function that adds every number in a list could be described as “Return the sum of the numbers in the list.” That sentence illustrates the task.

![A Python function returns the sum of a list of values. Its companion reference description reads, “Return the sum of the values.”](docs/images/code-to-comment.png)

## How it works

The model learns from functions paired with their existing descriptions in [CodeSearchNet](https://huggingface.co/datasets/claudios/code_search_net). BERT turns the code into a representation without updating its own weights. A smaller model called a GRU learns to turn that representation into a comment, one piece of a word at a time. It uses attention to focus on different parts of the code as it writes.

The target collator inserts BOS and EOS as token IDs and reserves room for both when truncating long comments. Training and evaluation use the same data loader.

## Explore the dataset

Use Python 3.10 or newer. From the repository root, set up an environment and run the dataset inspection script.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python analyze_data.py --config configs/default.yaml --split all --max_samples 5000
```

The default configuration loads the Python subset from Hugging Face. The script reports how many examples it inspected and how long the functions and comments are. Change the dataset or language in [`configs/default.yaml`](configs/default.yaml).

## Training and evaluation

Both scripts read the dataset name and language from [`configs/default.yaml`](configs/default.yaml) and download the data from Hugging Face on first use. Training needs the `bert-base-uncased` weights, which are also downloaded automatically.

```bash
# Train. Checkpoints and tokenizers are written to runs/exp1/ by default.
python train.py --config configs/default.yaml

# Evaluate a saved model on the test split and save predictions for review.
python evaluate.py --config configs/default.yaml \
  --checkpoint runs/exp1/best-model.pt \
  --output_jsonl runs/exp1/predictions.jsonl
```

- [`train.py`](train.py) trains the comment generator. It saves `best-model.pt` (when a validation split is available), per-epoch checkpoints, `final-model.pt` and the tokenizers.
- [`evaluate.py`](evaluate.py) compares generated comments with the reference descriptions using BLEU and ROUGE-L, which measure how much the text overlaps. It can also save the predictions and references for manual review.

For a quick smoke test, set `data.max_samples` in the config to a small number and pass `--epochs 1` to `train.py`. Training the full model needs a GPU to run in reasonable time. This repository does not include trained weights or reported scores.
