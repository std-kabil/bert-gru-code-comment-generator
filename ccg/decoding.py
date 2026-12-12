from typing import List, Optional, Tuple

import torch

from .model import Seq2SeqModel


def greedy_decode(
    model: Seq2SeqModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_len: int,
    bos_id: Optional[int],
    eos_id: Optional[int],
    pad_id: Optional[int] = None,
) -> torch.Tensor:
    """Greedy decoding. Returns generated ids (B, T)."""
    model.eval()
    with torch.no_grad():
        enc_outputs, pooled = model.encode(input_ids, attention_mask)
        hidden = model.init_decoder_state(pooled)
        B = input_ids.size(0)
        device = input_ids.device

        if bos_id is None:
            raise ValueError("bos_id must be provided for decoding")

        gen = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        inp = gen[:, 0]
        for _ in range(max_len - 1):
            logits, hidden, _ = model.decoder.forward_step(
                inp, hidden, enc_outputs, enc_mask=attention_mask
            )
            inp = logits.argmax(dim=-1)
            gen = torch.cat([gen, inp.unsqueeze(1)], dim=1)
            if eos_id is not None:
                # Stop early if all sequences have ended
                if ((gen == eos_id).any(dim=1)).all():
                    break
        return gen


def ids_to_text(tokenizer, ids: torch.Tensor) -> List[str]:
    """Convert a tensor of ids (B, T) to list of strings."""
    result = []
    ids = ids.detach().cpu().tolist()
    for seq in ids:
        # Remove everything after EOS, and skip BOS
        text_ids: List[int] = []
        for i, tid in enumerate(seq):
            text_ids.append(tid)
            if tokenizer.eos_token_id is not None and tid == tokenizer.eos_token_id:
                break
        # drop BOS
        if tokenizer.bos_token_id is not None and len(text_ids) > 0 and text_ids[0] == tokenizer.bos_token_id:
            text_ids = text_ids[1:]
        # drop EOS
        if tokenizer.eos_token_id is not None and len(text_ids) > 0 and text_ids[-1] == tokenizer.eos_token_id:
            text_ids = text_ids[:-1]
        result.append(tokenizer.decode(text_ids, skip_special_tokens=True))
    return result
