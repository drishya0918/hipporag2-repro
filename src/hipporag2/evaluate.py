import json
import sys

import numpy as np

from hipporag2.config import QUESTIONS_PATH, RESULTS_DIR
from hipporag2.metrics import exact_match, f1_score, recall_at_k
from hipporag2.qa import answer_question
# Each ablation is just a name -> the settings it changes
VARIANTS = {
    "hipporag": {},
    "hipporag_nofilter": {"use_filter": False},
    "hipporag_w0.01": {"passage_weight": 0.01},
    "hipporag_w0.1": {"passage_weight": 0.1},
    "hipporag_w0.3": {"passage_weight": 0.3},
    "hipporag_soft": {"soft_fallback": True},
}

def load_retriever(method: str):
    if method == "dense":
        from hipporag2.retrieve import DenseRetriever
        return DenseRetriever()
    if method in VARIANTS:
        from hipporag2.hipporag import HippoRAG2Retriever
        return HippoRAG2Retriever(**VARIANTS[method])
    raise ValueError(f"Unknown method '{method}'. Choose from: dense, {', '.join(VARIANTS)}")

def summarize(method: str, records: list) -> dict:
    summary = {
        "method": method,
        "num_questions": len(records),
        "recall@2": float(np.mean([r["recall@2"] for r in records])),
        "recall@5": float(np.mean([r["recall@5"] for r in records])),
        "EM": float(np.mean([r["em"] for r in records])),
        "F1": float(np.mean([r["f1"] for r in records])),
    }
    fallbacks = [r["fallback"] for r in records if r["fallback"] is not None]
    if fallbacks:
        summary["fallback_rate"] = float(np.mean(fallbacks))
    by_hops = {}
    for r in records:
        by_hops.setdefault(r["num_hops"], []).append(r["recall@5"])
    summary["recall@5_by_hops"] = {str(h): float(np.mean(v)) for h, v in sorted(by_hops.items())}
    return summary


def evaluate(method: str, n: int):
    retriever = load_retriever(method)
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)[:n]

    records = []
    for i, q in enumerate(questions):
        top = retriever.retrieve(q["question"], k=5)
        ids = [pid for pid, _ in top]
        passages = [retriever.corpus[int(pid[1:])] for pid in ids]
        pred, raw = answer_question(q["question"], passages)

        record = {
            "id": q["id"],
            "question": q["question"],
            "gold_answers": q["answers"],
            "prediction": pred,
            "em": exact_match(pred, q["answers"]),
            "f1": f1_score(pred, q["answers"]),
            "recall@2": recall_at_k(ids, q["gold_passage_ids"], k=2),
            "recall@5": recall_at_k(ids, q["gold_passage_ids"], k=5),
            "retrieved_ids": ids,
            "num_hops": q["num_hops"],
            "fallback": getattr(retriever, "last_used_fallback", None),
            "raw_response": raw,
        }
        records.append(record)
        print(f"[{i + 1}/{n}] R@5={record['recall@5']:.2f} EM={record['em']:.0f} "
              f"F1={record['f1']:.2f} | pred: {pred} | gold: {q['answers'][0]}")

    summary = summarize(method, records)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{method}_n{n}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, ensure_ascii=False, indent=1)

    print("\n=== Summary ===")
    for key, value in summary.items():
        print(f"{key}: {value:.3f}" if isinstance(value, float) else f"{key}: {value}")
    print("Saved to", out_path)


def compare(n: int, methods: list):
    summaries = []
    for method in methods:
        path = RESULTS_DIR / f"{method}_n{n}.json"
        if not path.exists():
            print(f"Missing {path}. Run: python src/hipporag2/evaluate.py {method} {n}")
            return
        with open(path, encoding="utf-8") as f:
            summaries.append(json.load(f)["summary"])

    metrics = ["recall@2", "recall@5", "EM", "F1"]
    lines = ["| Method | " + " | ".join(metrics) + " | Fallback |",
             "|---" * (len(metrics) + 2) + "|"]
    for s in summaries:
        fallback = f"{s['fallback_rate']:.0%}" if "fallback_rate" in s else "-"
        lines.append(f"| {s['method']} | " + " | ".join(f"{s[m]:.3f}" for m in metrics)
                     + f" | {fallback} |")
    table = "\n".join(lines)

    print(table)
    with open(RESULTS_DIR / f"comparison_n{n}.md", "w", encoding="utf-8") as f:
        f.write(table + "\n")

if __name__ == "__main__":
    command = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if command == "compare":
        methods = sys.argv[3:] or ["dense", "hipporag"]
        compare(n, methods)
    else:
        evaluate(command, n)