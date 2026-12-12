from dataclasses import dataclass
from typing import Optional

from transformers import AutoTokenizer


@dataclass
class Tokenizers:
    code: AutoTokenizer
    comment: AutoTokenizer


def load_tokenizers(code_name_or_path: str,
                    comment_name_or_path: Optional[str] = None,
                    bos_token: str = "<s>",
                    eos_token: str = "</s>",
                    pad_token: str = "[PAD]") -> Tokenizers:
    """Load code and comment tokenizers, ensuring BOS/EOS for targets.

    If comment_name_or_path is None, reuse the code tokenizer.
    """
    code_tok = AutoTokenizer.from_pretrained(code_name_or_path, use_fast=True)

    if comment_name_or_path is None:
        comment_tok = AutoTokenizer.from_pretrained(code_name_or_path, use_fast=True)
    else:
        comment_tok = AutoTokenizer.from_pretrained(comment_name_or_path, use_fast=True)

    # Ensure pad token exists
    if code_tok.pad_token is None:
        code_tok.add_special_tokens({"pad_token": pad_token})
    if comment_tok.pad_token is None:
        comment_tok.add_special_tokens({"pad_token": pad_token})

    # Add BOS/EOS for the comment tokenizer if missing
    special_tokens = {}
    if comment_tok.bos_token is None:
        special_tokens["bos_token"] = bos_token
    if comment_tok.eos_token is None:
        special_tokens["eos_token"] = eos_token
    if special_tokens:
        comment_tok.add_special_tokens(special_tokens)

    return Tokenizers(code=code_tok, comment=comment_tok)
