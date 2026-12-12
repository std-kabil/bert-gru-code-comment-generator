import argparse
from collections import Counter
from typing import Optional

from datasets import load_dataset, Dataset
from ccg.config import Config
from ccg.tokenization import load_tokenizers

REQUIRED_CODE_FIELD = "func_code_string"
REQUIRED_DOC_FIELD = "func_documentation_string"
LANG_FIELD = "language"


def parse_args():
    p = argparse.ArgumentParser(description="Analyze CodeSearchNet data from Hugging Face")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--split", type=str, default="train", choices=["train", "validation", "test", "all"], help="Split to analyze")
    p.add_argument("--max_samples", type=int, default=None, help="Limit samples for quick analysis")
    return p.parse_args()


def load_hf_split(dataset_name: str, split_name: str) -> Optional[Dataset]:
    """Load a single split from Hugging Face dataset."""
    try:
        # Handle 'validation' vs 'valid' naming
        actual_split = split_name
        if split_name == "validation":
            # Try validation first, fall back to valid
            try:
                ds = load_dataset(dataset_name, split="validation")
                return ds
            except:
                actual_split = "valid"
        
        ds = load_dataset(dataset_name, split=actual_split)
        return ds
    except Exception as e:
        print(f"[analyze_data] Failed to load split '{split_name}' from '{dataset_name}': {e}")
        return None


def main():
    args = parse_args()
    cfg = Config.from_yaml(args.config)

    # Tokenizers (for token length stats)
    toks = load_tokenizers(
        cfg.get("tokenizer.code_name_or_path"),
        cfg.get("tokenizer.comment_name_or_path"),
        bos_token=cfg.get("tokenizer.add_special_tokens.bos_token", "<s>"),
        eos_token=cfg.get("tokenizer.add_special_tokens.eos_token", "</s>"),
        pad_token=cfg.get("tokenizer.add_special_tokens.pad_token", "[PAD]"),
    )

    dataset_name = cfg.get("data.dataset_name")
    if not dataset_name:
        print("[analyze_data] No dataset_name specified in config. Set data.dataset_name (e.g., 'claudios/code_search_net')")
        return

    print(f"Loading dataset '{dataset_name}' from Hugging Face Hub...")
    
    splits = {}
    if args.split in ("train", "all"):
        splits["train"] = load_hf_split(dataset_name, "train")
    if args.split in ("validation", "all"):
        splits["validation"] = load_hf_split(dataset_name, "validation")
    if args.split in ("test", "all"):
        splits["test"] = load_hf_split(dataset_name, "test")

    language = cfg.get("data.language")

    any_output = False
    for name, ds in splits.items():
        if ds is None:
            print(f"[{name}] No data loaded for this split.")
            continue
        if language and LANG_FIELD in ds.column_names:
            ds = ds.filter(lambda ex: ex.get(LANG_FIELD, None) == language)

        keep_cols = [c for c in [REQUIRED_CODE_FIELD, REQUIRED_DOC_FIELD, LANG_FIELD] if c in ds.column_names]
        ds = ds.select_columns(keep_cols)

        if args.max_samples is not None:
            ds = ds.select(range(min(args.max_samples, ds.num_rows)))

        n = ds.num_rows
        lang_counts = Counter(ds[LANG_FIELD]) if LANG_FIELD in ds.column_names else {}

        # Compute lengths
        def add_lengths(batch):
            codes = batch[REQUIRED_CODE_FIELD]
            docs = batch[REQUIRED_DOC_FIELD]
            code_char = [len(c or "") for c in codes]
            doc_char = [len(d or "") for d in docs]
            code_tok = [len(ids) for ids in toks.code(codes, padding=False, truncation=True, max_length=cfg.get("tokenizer.max_src_len", 512))["input_ids"]]
            doc_tok = [len(ids) for ids in toks.comment([f"{toks.comment.bos_token} "+d+f" {toks.comment.eos_token}" for d in docs], padding=False, truncation=True, max_length=cfg.get("tokenizer.max_tgt_len", 64))["input_ids"]]
            return {
                "code_char_len": code_char,
                "doc_char_len": doc_char,
                "code_tok_len": code_tok,
                "doc_tok_len": doc_tok,
            }

        ds2 = ds.map(add_lengths, batched=True, remove_columns=keep_cols)

        def avg(key: str) -> float:
            vals = ds2[key]
            return float(sum(vals)) / max(len(vals), 1)

        print(f"\n== Split: {name} ==")
        print({
            "num_rows": n,
            "language_filter": language,
            "languages": dict(lang_counts),
            "avg_code_chars": round(avg("code_char_len"), 2),
            "avg_doc_chars": round(avg("doc_char_len"), 2),
            "avg_code_tokens": round(avg("code_tok_len"), 2),
            "avg_doc_tokens": round(avg("doc_tok_len"), 2),
        })
        any_output = True

    if not any_output:
        print("No splits produced output. Verify your data.dataset_name in configs/default.yaml.")


if __name__ == "__main__":
    main()
