import json
from pathlib import Path

from hipporag2.data import passage_key

RAW_PATH = Path("data/musique.json")
OUT_DIR = Path("data/processed_small")
N_QUESTIONS = 100


def main():
    with open(RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)[:N_QUESTIONS]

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

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
    with open(OUT_DIR / "questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=1)

    print("Questions:", len(questions))
    print("Passages (after removing duplicates):", len(corpus))
    print("Questions with no gold passages:", sum(1 for q in questions if not q["gold_passage_ids"]))


if __name__ == "__main__":
    main()