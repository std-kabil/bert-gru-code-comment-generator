from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader

from .tokenization import Tokenizers


REQUIRED_CODE_FIELD = "func_code_string"
REQUIRED_DOC_FIELD = "func_documentation_string"
LANG_FIELD = "language"


def _load_hf_dataset(
    dataset_name: str,
    config_name: Optional[str] = None,
) -> Dict[str, Dataset]:
    """Load dataset from Hugging Face Hub.
    
    Args:
        dataset_name: HF dataset identifier (e.g., 'claudios/code_search_net')
        config_name: Dataset config/subset (e.g., 'python', 'java', 'all')
    
    Returns:
        Dict mapping split names to Dataset objects
    """
    try:
        ds = load_dataset(dataset_name, config_name)
        # Map 'validation' to 'validation' if it exists, otherwise try 'valid'
        splits = {}
        if "train" in ds:
            splits["train"] = ds["train"]
        if "validation" in ds:
            splits["validation"] = ds["validation"]
        elif "valid" in ds:
            splits["validation"] = ds["valid"]
        if "test" in ds:
            splits["test"] = ds["test"]
        return splits
    except Exception as e:
        raise RuntimeError(
            f"Failed to load dataset '{dataset_name}' (config: {config_name}) from Hugging Face: {e}"
        ) from e


def _filter_language(ds: Dataset, language: Optional[str]) -> Dataset:
    if language is None:
        return ds
    if LANG_FIELD not in ds.column_names:
        return ds
    return ds.filter(lambda ex: ex.get(LANG_FIELD, None) == language)


def _select_columns(ds: Dataset) -> Dataset:
    keep = [c for c in [REQUIRED_CODE_FIELD, REQUIRED_DOC_FIELD, LANG_FIELD] if c in ds.column_names]
    for m in [REQUIRED_CODE_FIELD, REQUIRED_DOC_FIELD]:
        if m not in ds.column_names:
            raise ValueError(f"Dataset is missing required column '{m}'. Available: {ds.column_names}")
    return ds.select_columns(keep)


@dataclass
class CollateConfig:
    max_src_len: int
    max_tgt_len: int
    pad_to_multiple_of: Optional[int] = 8


def make_collate_fn(toks: Tokenizers, cfg: CollateConfig):
    pad_id_src = toks.code.pad_token_id
    pad_id_tgt = toks.comment.pad_token_id
    bos_id = toks.comment.bos_token_id
    eos_id = toks.comment.eos_token_id

    def collate(batch: List[Dict[str, str]]) -> Dict[str, torch.Tensor]:
        codes = [ex[REQUIRED_CODE_FIELD] for ex in batch]
        docs = [ex[REQUIRED_DOC_FIELD] for ex in batch]

        code_enc = toks.code(
            codes, padding=False, truncation=True, max_length=cfg.max_src_len, return_attention_mask=False
        )

        if cfg.max_tgt_len < int(bos_id is not None) + int(eos_id is not None):
            raise ValueError("max_tgt_len must leave room for the configured BOS and EOS tokens")

        # Encode only the comment body, then reserve space for boundary tokens.
        # This prevents automatic CLS/SEP insertion and keeps EOS when the body
        # is truncated to max_tgt_len.
        tgt_body_enc = toks.comment(
            docs,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
        )
        target_sequences = []
        boundary_tokens = int(bos_id is not None) + int(eos_id is not None)
        body_budget = cfg.max_tgt_len - boundary_tokens
        for body_ids in tgt_body_enc["input_ids"]:
            sequence = []
            if bos_id is not None:
                sequence.append(bos_id)
            sequence.extend(body_ids[:body_budget])
            if eos_id is not None:
                sequence.append(eos_id)
            target_sequences.append(sequence)

        def pad_sequences(seqs: List[List[int]], pad_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
            max_len = max(len(s) for s in seqs) if seqs else 0
            if cfg.pad_to_multiple_of and max_len > 0:
                m = cfg.pad_to_multiple_of
                max_len = ((max_len + m - 1) // m) * m
            out = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                L = min(len(s), max_len)
                if L:
                    out[i, :L] = torch.tensor(s[:L], dtype=torch.long)
                    attn[i, :L] = 1
            return out, attn

        input_ids, attention_mask = pad_sequences(code_enc["input_ids"], pad_id_src)
        labels, labels_mask = pad_sequences(target_sequences, pad_id_tgt)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "labels_mask": labels_mask,
        }

    return collate


def build_dataloaders(
    dataset_name: str,
    language: Optional[str],
    tokenizers: Tokenizers,
    batch_size: int,
    num_workers: int,
    max_samples: Optional[int],
    max_src_len: int,
    max_tgt_len: int,
) -> Dict[str, DataLoader]:
    """Build dataloaders from Hugging Face dataset.
    
    Args:
        dataset_name: HF dataset identifier
        language: Filter by language (e.g., 'python'); also used as config_name
        tokenizers: Code and comment tokenizers
        batch_size: Batch size
        num_workers: Number of dataloader workers
        max_samples: Limit samples per split (for debugging)
        max_src_len: Max source sequence length
        max_tgt_len: Max target sequence length
    
    Returns:
        Dict mapping split names to DataLoader objects
    """
    # Use language as config_name for datasets like claudios/code_search_net
    config_name = language if language else "all"
    splits = _load_hf_dataset(dataset_name, config_name=config_name)
    dls: Dict[str, DataLoader] = {}

    collate = make_collate_fn(tokenizers, CollateConfig(max_src_len=max_src_len, max_tgt_len=max_tgt_len))

    for name, ds in splits.items():
        ds = _filter_language(ds, language)
        ds = _select_columns(ds)
        if max_samples is not None:
            ds = ds.select(range(min(max_samples, ds.num_rows)))
        dl = DataLoader(ds, batch_size=batch_size, shuffle=(name == "train"), num_workers=num_workers, collate_fn=collate)
        dls[name] = dl

    return dls
