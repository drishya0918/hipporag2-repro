import re
import string
from collections import Counter


def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation, articles (a/an/the) and extra spaces."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, answers: list[str]) -> float:
    """1.0 if the prediction matches ANY accepted answer exactly, else 0.0."""
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(a) for a in answers))


def _f1_single(prediction: str, answer: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(answer).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def f1_score(prediction: str, answers: list[str]) -> float:
    """Word-overlap F1 against the BEST matching accepted answer."""
    return max(_f1_single(prediction, a) for a in answers)


def recall_at_k(retrieved_ids: list[str], gold_ids: list[str], k: int = 5) -> float:
    """Fraction of gold passages that appear in the top-k retrieved."""
    top_k = set(retrieved_ids[:k])
    found = sum(1 for g in gold_ids if g in top_k)
    return found / len(gold_ids)