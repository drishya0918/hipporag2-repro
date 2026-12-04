import json
from pathlib import Path

import numpy as np

from hipporag2.embed import embed_corpus, embed_texts
from hipporag2.metrics import recall_at_k

CORPUS_PATH = Path("data/processed/corpus.json")
QUESTIONS_PATH = Path("data/processed/questions.json")

# bge models recommend this prefix on QUESTIONS (not on passages)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    """Plain embedding search: the 'normal RAG' baseline."""

    def __init__(self):
        with open(CORPUS_PATH, encoding="utf-8") as f:
            self.corpus = json.load(f)
        self.ids = [p["id"] for p in self.corpus]
        self.passage_vectors = embed_corpus()  # loads from cache

    def scores(self, question: str) -> np.ndarray:
        """Similarity of the question to every passage (one number each)."""
        q_vec = embed_texts([QUERY_PREFIX + question])[0]
        return self.passage_vectors @ q_vec

    def retrieve(self, question: str, k: int = 5) -> list[tuple[str, float]]:
        """Return the top-k (passage_id, score) pairs, best first."""
        s = self.scores(question)
        top = np.argsort(-s)[:k]
        return [(self.ids[i], float(s[i])) for i in top]


def main():
    retriever = DenseRetriever()
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    # Embed all 1,000 questions at once (much faster than one by one)
    q_vecs = embed_texts([QUERY_PREFIX + q["question"] for q in questions], show_progress=True)
    all_scores = q_vecs @ retriever.passage_vectors.T  # shape: (1000, 11656)

    r2, r5 = [], []
    by_hops = {}
    for i, q in enumerate(questions):
        top = np.argsort(-all_scores[i])[:5]
        retrieved = [retriever.ids[j] for j in top]
        r2.append(recall_at_k(retrieved, q["gold_passage_ids"], k=2))
        r5.append(recall_at_k(retrieved, q["gold_passage_ids"], k=5))
        by_hops.setdefault(q["num_hops"], []).append(r5[-1])

    print(f"\nRecall@2: {np.mean(r2):.3f}")
    print(f"Recall@5: {np.mean(r5):.3f}")
    for h in sorted(by_hops):
        print(f"  {h}-hop questions: recall@5 = {np.mean(by_hops[h]):.3f}  (n={len(by_hops[h])})")

    # Look at one example with your own eyes
    q = questions[0]
    print("\nQuestion:", q["question"])
    print("Gold passages:", q["gold_passage_ids"])
    for pid, score in retriever.retrieve(q["question"], k=5):
        title = retriever.corpus[int(pid[1:])]["title"]
        mark = "GOLD" if pid in q["gold_passage_ids"] else "    "
        print(f"  {mark} {pid:>7}  {score:.3f}  {title}")


if __name__ == "__main__":
    main()