import argparse
import json
import os
from typing import List

import torch

from ccg.config import Config
from ccg.tokenization import load_tokenizers
from ccg.data import build_dataloaders
from ccg.model import Seq2SeqModel
from ccg.decoding import greedy_decode, ids_to_text
from ccg.metrics import compute_metrics


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Code Comment Generator")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (*.pt)")
    p.add_argument("--split", type=str, default="test", choices=["test", "validation"], help="Dataset split to evaluate")
    p.add_argument("--num_batches", type=int, default=None, help="Limit number of batches for quick eval")
    p.add_argument("--output_jsonl", type=str, default=None, help="Where to save predictions as JSONL")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    device = cfg.device()

    # Tokenizers
    toks = load_tokenizers(
        cfg.get("tokenizer.code_name_or_path"),
        cfg.get("tokenizer.comment_name_or_path"),
        bos_token=cfg.get("tokenizer.add_special_tokens.bos_token", "<s>"),
        eos_token=cfg.get("tokenizer.add_special_tokens.eos_token", "</s>"),
        pad_token=cfg.get("tokenizer.add_special_tokens.pad_token", "[PAD]"),
    )

    # Dataloaders
    dls = build_dataloaders(
        dataset_name=cfg.get("data.dataset_name", "claudios/code_search_net"),
        language=cfg.get("data.language"),
        tokenizers=toks,
        batch_size=cfg.get("train.batch_size", 8),
        num_workers=cfg.get("data.num_workers", 4),
        max_samples=cfg.get("data.max_samples"),
        max_src_len=cfg.get("tokenizer.max_src_len", 512),
        max_tgt_len=cfg.get("tokenizer.max_tgt_len", 64),
    )

    dl = dls.get(args.split)
    if dl is None:
        raise RuntimeError(f"No data found for split '{args.split}'. Check data.dataset_name in the config.")

    # Model
    tgt_vocab_size = len(toks.comment)
    model = Seq2SeqModel(
        bert_name_or_path=cfg.get("model.bert_name_or_path", "bert-base-uncased"),
        tgt_vocab_size=tgt_vocab_size,
        decoder_hidden_size=cfg.get("model.decoder_hidden_size", 768),
        decoder_layers=cfg.get("model.decoder_layers", 1),
        dropout=cfg.get("model.dropout", 0.1),
        freeze_bert=cfg.get("model.freeze_bert", True),
        tie_embeddings=cfg.get("model.tie_embeddings", True),
    ).to(device)

    state_dict = torch.load(args.checkpoint, map_location=device)
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)

    max_len = cfg.get("inference.max_gen_len", 64)
    bos_id = toks.comment.bos_token_id
    eos_id = toks.comment.eos_token_id

    preds_text: List[str] = []
    refs_text: List[str] = []
    records = []

    model.eval()
    with torch.no_grad():
        for i, batch in enumerate(dl, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            gen_ids = greedy_decode(
                model,
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_len=max_len,
                bos_id=bos_id,
                eos_id=eos_id,
                pad_id=toks.comment.pad_token_id,
            )

            preds = ids_to_text(toks.comment, gen_ids)
            refs = ids_to_text(toks.comment, labels)

            preds_text.extend(preds)
            refs_text.extend(refs)

            if args.output_jsonl:
                for p, r in zip(preds, refs):
                    records.append({"prediction": p, "reference": r})

            if args.num_batches is not None and i >= args.num_batches:
                break

    metrics = compute_metrics(preds_text, refs_text)
    print({"num_examples": len(preds_text), **metrics})

    if args.output_jsonl:
        output_parent = os.path.dirname(args.output_jsonl)
        if output_parent:
            os.makedirs(output_parent, exist_ok=True)
        with open(args.output_jsonl, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"Saved predictions to {args.output_jsonl}")


if __name__ == "__main__":
    main()
