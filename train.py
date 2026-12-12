import argparse
import os
import shutil
from datetime import datetime

import torch

from ccg.config import Config, set_seed
from ccg.tokenization import load_tokenizers
from ccg.data import build_dataloaders
from ccg.model import Seq2SeqModel
from ccg.train_utils import TrainState, create_optimizer_scheduler, train_one_epoch, evaluate_teacher_forced, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description="Train Code Comment Generator (BERT encoder + GRU decoder)")
    p.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    p.add_argument("--output_dir", type=str, default=None, help="Override output dir")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs")
    p.add_argument("--seed", type=int, default=None, help="Override seed")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config.from_yaml(args.config)

    # Seed & device
    seed = args.seed if args.seed is not None else cfg.get("project.seed", 42)
    set_seed(seed)
    device = cfg.device()

    # Output dir
    out_dir = args.output_dir or cfg.get("project.output_dir", f"runs/exp-{datetime.now().strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out_dir, exist_ok=True)
    # Save a copy of the config for reproducibility
    shutil.copy2(args.config, os.path.join(out_dir, "config.yaml"))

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

    train_dl = dls.get("train")
    val_dl = dls.get("validation")

    if train_dl is None:
        raise RuntimeError("No training data found. Check data.dataset_name and data.language in the config.")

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

    # Optimizer & scheduler
    max_epochs = args.epochs if args.epochs is not None else cfg.get("train.max_epochs", 3)
    total_steps = len(train_dl) * max_epochs
    optimizer, scheduler = create_optimizer_scheduler(
        model,
        lr=cfg.get("train.lr", 1e-3),
        weight_decay=cfg.get("train.weight_decay", 0.01),
        total_steps=total_steps,
        warmup_ratio=cfg.get("train.warmup_ratio", 0.05),
    )

    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg.get("train.fp16", True) and torch.cuda.is_available()))
    state = TrainState(model=model, optimizer=optimizer, scheduler=scheduler, scaler=scaler, step=0)

    pad_id = toks.comment.pad_token_id

    # Training loop
    best_val = None
    for epoch in range(1, max_epochs + 1):
        print(f"\n==== EPOCH {epoch}/{max_epochs} ====")
        train_stats = train_one_epoch(
            state,
            train_dl,
            device=device,
            pad_id=pad_id,
            label_smoothing=cfg.get("train.label_smoothing", 0.1),
            teacher_forcing=cfg.get("train.teacher_forcing", 0.5),
            log_every_steps=cfg.get("logging.log_every_steps", 50),
            fp16=cfg.get("train.fp16", True),
        )
        print(f"train: {train_stats}")

        if val_dl is not None:
            val_stats = evaluate_teacher_forced(
                state, val_dl, device=device, pad_id=pad_id, label_smoothing=cfg.get("train.label_smoothing", 0.1)
            )
            print(f"val: {val_stats}")
            cur_val = val_stats["val_loss"]
            if best_val is None or cur_val < best_val:
                best_val = cur_val
                # Save best model
                best_path = os.path.join(out_dir, "best-model.pt")
                torch.save(state.model.state_dict(), best_path)
                print(f"Saved best model to {best_path}")

        if cfg.get("train.save_every_epochs", 1):
            ckpt_path = save_checkpoint(state, out_dir, epoch)
            print(f"Saved checkpoint: {ckpt_path}")

    # Save final model and tokenizer
    final_path = os.path.join(out_dir, "final-model.pt")
    torch.save(state.model.state_dict(), final_path)
    print(f"Saved final model to {final_path}")

    # Save tokenizers (especially comment tokenizer with added special tokens)
    toks_dir = os.path.join(out_dir, "tokenizers")
    os.makedirs(toks_dir, exist_ok=True)
    toks.code.save_pretrained(os.path.join(toks_dir, "code"))
    toks.comment.save_pretrained(os.path.join(toks_dir, "comment"))
    print(f"Saved tokenizers to {toks_dir}")


if __name__ == "__main__":
    main()
