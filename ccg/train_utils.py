import math
import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import GradScaler, autocast

from .model import Seq2SeqModel


@dataclass
class TrainState:
    model: Seq2SeqModel
    optimizer: torch.optim.Optimizer
    scheduler: Optional[LambdaLR]
    scaler: Optional[GradScaler]
    step: int = 0


def create_optimizer_scheduler(model: torch.nn.Module, lr: float, weight_decay: float, total_steps: int, warmup_ratio: float) -> (torch.optim.Optimizer, LambdaLR):
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)

    def lr_lambda(current_step: int):
        warmup_steps = int(total_steps * warmup_ratio)
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(0.0, (total_steps - current_step) / max(1, total_steps - warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def compute_ce_loss(logits: torch.Tensor, labels: torch.Tensor, pad_id: int, label_smoothing: float = 0.0) -> torch.Tensor:
    # logits: (B, T-1, V), labels: (B, T) including BOS at position 0; we predict labels[:,1:]
    if logits.size(1) != max(labels.size(1) - 1, 0):
        # Adjust in case of empty
        T = max(labels.size(1) - 1, 0)
        logits = logits[:, :T]
    target = labels[:, 1:].contiguous()
    loss_fct = nn.CrossEntropyLoss(ignore_index=pad_id, label_smoothing=label_smoothing)
    B, Tm1, V = logits.size(0), logits.size(1), logits.size(2)
    loss = loss_fct(logits.view(B * Tm1, V), target.view(B * Tm1))
    return loss


def save_checkpoint(state: TrainState, output_dir: str, epoch: int):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"checkpoint-epoch{epoch}.pt")
    torch.save({
        "model": state.model.state_dict(),
        "optimizer": state.optimizer.state_dict(),
        "scheduler": state.scheduler.state_dict() if state.scheduler is not None else None,
        "scaler": state.scaler.state_dict() if state.scaler is not None else None,
        "step": state.step,
        "epoch": epoch,
    }, path)
    return path


def train_one_epoch(
    state: TrainState,
    dataloader,
    device: torch.device,
    pad_id: int,
    label_smoothing: float,
    teacher_forcing: float,
    log_every_steps: int,
    fp16: bool,
) -> Dict[str, float]:
    state.model.train()
    running_loss = 0.0
    total_tokens = 0

    for step, batch in enumerate(dataloader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        state.optimizer.zero_grad(set_to_none=True)

        if fp16 and torch.cuda.is_available():
            with autocast(dtype=torch.float16):
                logits, _ = state.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    teacher_forcing=teacher_forcing,
                )
                loss = compute_ce_loss(logits, labels, pad_id, label_smoothing)
            # Backward with scaler
            state.scaler.scale(loss).backward()
            # Unscale and clip before stepping
            state.scaler.unscale_(state.optimizer)
            nn.utils.clip_grad_norm_(state.model.parameters(), max_norm=1.0)
            state.scaler.step(state.optimizer)
            state.scaler.update()
        else:
            logits, _ = state.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, teacher_forcing=teacher_forcing)
            loss = compute_ce_loss(logits, labels, pad_id, label_smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(state.model.parameters(), max_norm=1.0)
            state.optimizer.step()

        if state.scheduler is not None:
            state.scheduler.step()

        state.step += 1

        with torch.no_grad():
            # count non-pad target tokens (excluding BOS)
            tgt = labels[:, 1:]
            non_pad = (tgt != pad_id).sum().item()
            running_loss += loss.item() * max(non_pad, 1)
            total_tokens += max(non_pad, 1)

        if log_every_steps and step % log_every_steps == 0:
            avg_loss = running_loss / max(total_tokens, 1)
            ppl = math.exp(min(avg_loss, 20))
            print(f"step {step}: loss={avg_loss:.4f} ppl={ppl:.2f}")

    avg_loss = running_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    return {"loss": avg_loss, "ppl": ppl}


def evaluate_teacher_forced(state: TrainState, dataloader, device: torch.device, pad_id: int, label_smoothing: float) -> Dict[str, float]:
    state.model.eval()
    running_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            logits, _ = state.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels, teacher_forcing=1.0)
            loss = compute_ce_loss(logits, labels, pad_id, label_smoothing)
            tgt = labels[:, 1:]
            non_pad = (tgt != pad_id).sum().item()
            running_loss += loss.item() * max(non_pad, 1)
            total_tokens += max(non_pad, 1)
    avg_loss = running_loss / max(total_tokens, 1)
    ppl = math.exp(min(avg_loss, 20))
    return {"val_loss": avg_loss, "val_ppl": ppl}
