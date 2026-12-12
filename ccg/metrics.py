from typing import Dict, List

import sacrebleu
from rouge_score import rouge_scorer


def compute_metrics(preds: List[str], refs: List[str]) -> Dict[str, float]:
    assert len(preds) == len(refs)
    # SacreBLEU expects list of system outputs and list of list of references
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    r_scores = [scorer.score(ref, pred)["rougeL"].fmeasure for pred, ref in zip(preds, refs)]
    rouge_l = sum(r_scores) / max(len(r_scores), 1)

    return {
        "bleu": bleu,
        "rougeL": rouge_l,
    }
