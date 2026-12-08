import json
import sys
from pathlib import Path

from hipporag2.data import passage_key

RAW_PATH = Path("data/musique.json")


def main(start: int, end: int, out_dir: Path):
    with open(RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)[start:end]

    corpus, key_to_id, questions = [], {}, []
    for q in raw:
        gold_ids = []
        for p in q["paragraphs"]:
            key = passage_key(p["title"], p["paragraph_text"])
            if key not in key_to_id:  # new passage: give it the next ID
                pid = f"p{len(corpus)}"
                key_to_id[key] = pid
                corpus.append({"id": pid, "title": p["title"], "text": p["paragraph_text"]})
            if p["is_supporting"]:
                gold_ids.append(key_to_id[key])

        questions.append({
            "id": q["id"],
            "question": q["question"],
            "answers": [q["answer"]] + q["answer_aliases"],
            "gold_passage_ids": gold_ids,
            "num_hops": len(q["question_decomposition"]),
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
    with open(out_dir / "questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=1)

    print(f"Questions {start}-{end - 1} -> {out_dir}")
    print("Questions:", len(questions))
    print("Passages (after removing duplicates):", len(corpus))
    print("Questions with no gold passages:", sum(1 for q in questions if not q["gold_passage_ids"]))


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    out_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("data/processed_small")
    main(start, end, out_dir)