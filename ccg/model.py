from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel


class BahdanauAttention(nn.Module):
    def __init__(self, enc_hidden: int, dec_hidden: int):
        super().__init__()
        self.W1 = nn.Linear(enc_hidden, dec_hidden)
        self.W2 = nn.Linear(dec_hidden, dec_hidden)
        self.v = nn.Linear(dec_hidden, 1)

    def forward(
        self,
        enc_outputs: torch.Tensor,  # (B, S, H_e)
        dec_hidden: torch.Tensor,   # (1, B, H_d)
        enc_mask: Optional[torch.Tensor] = None,  # (B, S)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Score: v^T tanh(W1*enc + W2*h_t)
        # dec_hidden -> (B, 1, H_d)
        h = dec_hidden.transpose(0, 1)  # (B, 1, H_d)
        score = self.v(torch.tanh(self.W1(enc_outputs) + self.W2(h)))  # (B, S, 1)
        score = score.squeeze(-1)  # (B, S)

        if enc_mask is not None:
            score = score.masked_fill(enc_mask == 0, float('-inf'))

        attn_weights = torch.softmax(score, dim=-1)  # (B, S)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs)  # (B, 1, H_e)
        context = context.transpose(0, 1)  # (1, B, H_e)
        return context, attn_weights


class DecoderGRU(nn.Module):
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int, enc_hidden_size: int, dropout: float = 0.1, tie_embeddings: bool = True, num_layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.attn = BahdanauAttention(enc_hidden=enc_hidden_size, dec_hidden=hidden_size)
        self.gru = nn.GRU(embed_size + enc_hidden_size, hidden_size, num_layers=num_layers, batch_first=False)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, vocab_size)
        if tie_embeddings and embed_size == hidden_size:
            self.out.weight = self.embedding.weight

    def forward_step(
        self,
        input_tokens: torch.Tensor,  # (B,)
        last_hidden: torch.Tensor,   # (layers, B, H)
        enc_outputs: torch.Tensor,   # (B, S, H_e)
        enc_mask: Optional[torch.Tensor] = None,  # (B, S)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.dropout(self.embedding(input_tokens))  # (B, E)
        emb = emb.unsqueeze(0)  # (1, B, E)

        context, attn_weights = self.attn(enc_outputs, last_hidden[-1:], enc_mask)
        gru_input = torch.cat([emb, context], dim=-1)  # (1, B, E+H_e)
        output, hidden = self.gru(gru_input, last_hidden)  # output: (1, B, H)
        output = self.dropout(output)
        logits = self.out(output.squeeze(0))  # (B, V)
        return logits, hidden, attn_weights


class Seq2SeqModel(nn.Module):
    def __init__(
        self,
        bert_name_or_path: str,
        tgt_vocab_size: int,
        decoder_hidden_size: int = 768,
        decoder_layers: int = 1,
        dropout: float = 0.1,
        freeze_bert: bool = True,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(bert_name_or_path)
        enc_hidden = self.encoder.config.hidden_size
        if freeze_bert:
            for p in self.encoder.parameters():
                p.requires_grad = False

        # Optional projection if decoder hidden != enc hidden (we keep same dim by default)
        self.proj_dec_init = nn.Linear(enc_hidden, decoder_hidden_size)
        self.tanh = nn.Tanh()

        self.decoder = DecoderGRU(
            vocab_size=tgt_vocab_size,
            embed_size=decoder_hidden_size,
            hidden_size=decoder_hidden_size,
            enc_hidden_size=enc_hidden,
            dropout=dropout,
            tie_embeddings=tie_embeddings,
            num_layers=decoder_layers,
        )

    def init_decoder_state(self, pooled_output: torch.Tensor) -> torch.Tensor:
        # pooled_output: (B, H_e)
        h0 = self.tanh(self.proj_dec_init(pooled_output))  # (B, H_d)
        return h0.unsqueeze(0).expand(self.decoder.gru.num_layers, -1, -1).contiguous()

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        enc_outputs = outputs.last_hidden_state  # (B, S, H_e)
        pooled = outputs.pooler_output if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None else enc_outputs[:, 0]
        return enc_outputs, pooled

    def forward(
        self,
        input_ids: torch.Tensor,        # (B, S)
        attention_mask: torch.Tensor,    # (B, S)
        labels: Optional[torch.Tensor] = None,  # (B, T)
        teacher_forcing: float = 0.5,
        bos_id: Optional[int] = None,
        eos_id: Optional[int] = None,
        pad_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B = input_ids.size(0)
        device = input_ids.device

        enc_outputs, pooled = self.encode(input_ids, attention_mask)
        hidden = self.init_decoder_state(pooled)  # (layers, B, H_d)

        if labels is not None:
            T = labels.size(1)
            logits_steps = []
            # First input token to decoder: labels[:,0] should be BOS. If not provided, use bos_id.
            inp = labels[:, 0] if labels is not None else torch.full((B,), bos_id, dtype=torch.long, device=device)
            for t in range(1, T):
                step_logits, hidden, _ = self.decoder.forward_step(
                    inp, hidden, enc_outputs, enc_mask=attention_mask
                )
                logits_steps.append(step_logits.unsqueeze(1))  # (B,1,V)
                use_teacher = (torch.rand(1, device=device).item() < teacher_forcing) and labels is not None
                inp = labels[:, t] if use_teacher else step_logits.argmax(dim=-1)
            logits = torch.cat(logits_steps, dim=1) if logits_steps else torch.zeros(B, 0, self.decoder.out.out_features, device=device)
            return logits, None
        else:
            # Inference requires separate decoding utilities
            return torch.empty(0, device=device), None
