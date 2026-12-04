import json
from pathlib import Path

RAW_DIR = Path("data")
OUT_DIR = Path("data/processed")


def passage_key(title: str, text: str) -> str:
    """Identify a passage by its title AND text, since titles repeat."""
    return title.strip() + "\n" + text.strip()


def build_corpus():
    """Give every passage in the corpus a stable id like 'p0', 'p1', ..."""
    with open(RAW_DIR / "musique_corpus.json", encoding="utf-8") as f:
        raw = json.load(f)

    corpus = []
    key_to_id = {}
    for i, p in enumerate(raw):
        pid = f"p{i}"
        corpus.append({"id": pid, "title": p["title"], "text": p["text"]})
        key_to_id[passage_key(p["title"], p["text"])] = pid
    return corpus, key_to_id


def build_questions(key_to_id):
    """Keep only the fields we need, and link gold passages to corpus ids."""
    with open(RAW_DIR / "musique.json", encoding="utf-8") as f:
        raw = json.load(f)

    questions = []
    missing = 0
    for q in raw:
        gold_ids = []
        for p in q["paragraphs"]:
            if p["is_supporting"]:
                key = passage_key(p["title"], p["paragraph_text"])
                if key in key_to_id:
                    gold_ids.append(key_to_id[key])
                else:
                    missing += 1

        questions.append({
            "id": q["id"],
            "question": q["question"],
            "answers": [q["answer"]] + q["answer_aliases"],
            "gold_passage_ids": gold_ids,
            "num_hops": len(q["question_decomposition"]),
        })
    return questions, missing


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    corpus, key_to_id = build_corpus()
    questions, missing = build_questions(key_to_id)

    with open(OUT_DIR / "corpus.json", "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False, indent=1)
    with open(OUT_DIR / "questions.json", "w", encoding="utf-8") as f:
        json.dump(questions, f, ensure_ascii=False, indent=1)

    # Sanity checks: always print these
    print("Passages in corpus:", len(corpus))
    print("Unique passages:", len(key_to_id))
    print("Questions:", len(questions))
    print("Gold passages NOT found in corpus:", missing)
    print("Questions with no gold passages:", sum(1 for q in questions if not q["gold_passage_ids"]))

    hops = {}
    for q in questions:
        hops[q["num_hops"]] = hops.get(q["num_hops"], 0) + 1
    print("Questions by number of hops:", dict(sorted(hops.items())))

    print("\nExample:", json.dumps(questions[0], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()