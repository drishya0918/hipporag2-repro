import json
import sys
from pathlib import Path

import numpy as np

from hipporag2.llm import call_llm
from hipporag2.metrics import exact_match, f1_score, recall_at_k
from hipporag2.retrieve import DenseRetriever

QUESTIONS_PATH = Path("data/processed/questions.json")
RESULTS_DIR = Path("results")

QA_PROMPT = """Answer the question using ONLY the passages below.
The answer may require combining facts from more than one passage.
If the passages do not fully contain the answer, still give your single best
guess based on them. Never reply "not mentioned" or "unknown".

{passages}

Question: {question}

Think step by step in at most 3 short sentences.
Then give the final answer on the last line in exactly this format:
Answer: <short answer, written as it appears in the passages (e.g. a full date like "June 1982")>"""


def format_passages(passages: list[dict]) -> str:
    """Number the passages and show each title, so the model can tell them apart."""
    return "\n\n".join(
        f"Passage {i + 1} (title: {p['title']}):\n{p['text']}"
        for i, p in enumerate(passages)
    )


def extract_answer(response: str) -> str:
    """Keep only the text after the last 'Answer:'."""
    if "Answer:" in response:
        return response.rsplit("Answer:", 1)[1].strip()
    lines = response.strip().splitlines()
    return lines[-1].strip() if lines else ""


def answer_question(question: str, passages: list[dict]) -> tuple[str, str]:
    """Return (short answer, full model response)."""
    prompt = QA_PROMPT.format(passages=format_passages(passages), question=question)
    response = call_llm(prompt)
    return extract_answer(response), response


def main(n: int = 100):
    retriever = DenseRetriever()
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)[:n]

    records = []
    for i, q in enumerate(questions):
        top = retriever.retrieve(q["question"], k=5)
        ids = [pid for pid, _ in top]
        passages = [retriever.corpus[int(pid[1:])] for pid in ids]

        pred, raw = answer_question(q["question"], passages)
        em = exact_match(pred, q["answers"])
        f1 = f1_score(pred, q["answers"])

        records.append({
            "id": q["id"],
            "question": q["question"],
            "gold_answers": q["answers"],
            "prediction": pred,
            "em": em,
            "f1": f1,
            "recall@5": recall_at_k(ids, q["gold_passage_ids"], k=5),
            "retrieved_ids": ids,
            "num_hops": q["num_hops"],
            "raw_response": raw,
        })
        print(f"[{i + 1}/{n}] EM={em:.0f} F1={f1:.2f} | pred: {pred} | gold: {q['answers'][0]}")

    summary = {
        "method": "dense_baseline",
        "num_questions": n,
        "EM": float(np.mean([r["em"] for r in records])),
        "F1": float(np.mean([r["f1"] for r in records])),
        "recall@5": float(np.mean([r["recall@5"] for r in records])),
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"dense_baseline_n{n}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, ensure_ascii=False, indent=1)

    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
    print("Saved to", out_path)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    main(n)