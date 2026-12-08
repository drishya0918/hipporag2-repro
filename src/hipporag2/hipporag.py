import json
import sys

import igraph as ig
import numpy as np

from hipporag2.config import CACHE_DIR, QUESTIONS_PATH
from hipporag2.embed import embed_texts
from hipporag2.llm import call_llm
from hipporag2.metrics import recall_at_k
from hipporag2.openie import normalize_phrase, parse_json
from hipporag2.retrieve import QUERY_PREFIX, DenseRetriever

GRAPH_DIR = CACHE_DIR / "graph"

TOP_TRIPLES = 5         # candidate facts per question (paper)
MAX_FILTERED = 4        # facts the filter may keep (paper)
MAX_PHRASE_SEEDS = 5    # phrase seed nodes (paper)
PASSAGE_WEIGHT = 0.05   # weight factor for passage seeds (paper)
DAMPING = 0.5           # PPR damping factor (paper)

FILTER_PROMPT = """You are filtering facts for a question-answering system.
Answering the question may need several steps (multi-hop). A fact only has to
help with ONE step; it does not need to answer the whole question.

From the candidate facts below, select up to 4 facts that are relevant: facts
about the people, places or things the question mentions, or facts that could
be one step of the reasoning. Return an empty list ONLY if every fact is about
something unrelated to the question.
Only copy facts from the candidate list; never write new facts.

Reply with ONLY JSON in this format: {"fact": [["subject", "relation", "object"], ...]}

Example 1
Question: Which river flows through the city where Ada Lovelace was born?
Candidate facts: [["ada lovelace", "born in", "london"], ["ada lovelace", "worked with", "charles babbage"], ["london", "on river", "thames"], ["paris", "on river", "seine"]]
Output: {"fact": [["ada lovelace", "born in", "london"], ["london", "on river", "thames"]]}

Example 2 (the facts only cover the first step, which is still useful)
Question: In what year was the director of the film Night Harbour born?
Candidate facts: [["night harbour", "directed by", "maria lund"], ["night harbour", "released in", "1994"], ["harbour lights", "directed by", "tom reyes"]]
Output: {"fact": [["night harbour", "directed by", "maria lund"]]}

Example 3 (nothing relevant)
Question: Who founded the company that makes the Zephyr bicycle?
Candidate facts: [["zephyr", "is", "greek god of the west wind"], ["bank of america", "purchased", "fleetboston financial"]]
Output: {"fact": []}

Question: <<QUESTION>>
Candidate facts: <<FACTS>>
Output:"""


class HippoRAG2Retriever:
    def __init__(self, use_filter=True, passage_weight=PASSAGE_WEIGHT,
                 damping=DAMPING, graph_dir=GRAPH_DIR, soft_fallback=False):
        self.use_filter = use_filter          # False = the "no filter" ablation
        self.soft_fallback = soft_fallback    # True = our improvement
        self.passage_weight = passage_weight  # weight factor for passage seeds
        self.damping = damping                # PPR damping factor
        self.dense = DenseRetriever()         # for passage seeds and the fallback
        self.corpus = self.dense.corpus
        self.n_passages = len(self.corpus)
        self.g = ig.Graph.Read_Pickle(str(graph_dir / "graph.pkl"))
        self.node_index = {name: i for i, name in enumerate(self.g.vs["name"])}
        with open(graph_dir / "triples.json", encoding="utf-8") as f:
            self.triples = json.load(f)
        self.triple_vecs = np.load(graph_dir / "triple_embeddings.npy")
    # Step 1: query -> triples
    def top_triples(self, question):
        q_vec = embed_texts([QUERY_PREFIX + question])[0]
        scores = self.triple_vecs @ q_vec
        top = np.argsort(-scores)[:TOP_TRIPLES]
        return [(self.triples[i], float(scores[i])) for i in top]

    # Step 2: recognition memory (the LLM filter)
    def filter_triples(self, question, candidates):
        facts = [t for t, _ in candidates]
        prompt = (FILTER_PROMPT.replace("<<QUESTION>>", question)
                               .replace("<<FACTS>>", json.dumps(facts, ensure_ascii=False)))
        raw = call_llm(prompt)
        self.last_filter_raw = raw  # kept so debug mode can show it
        data = parse_json(raw)
        if not isinstance(data, dict):
            return []
        allowed = {tuple(t): score for t, score in candidates}
        kept = []
        for t in data.get("fact", []):
            if isinstance(t, list) and len(t) == 3:
                key = tuple(normalize_phrase(x) for x in t)
                if key in allowed and all(key != tuple(k) for k, _ in kept):
                    kept.append((list(key), allowed[key]))  # only facts that were offered
        return kept[:MAX_FILTERED]

    def retrieve(self, question, k=5, debug=False):
        candidates = self.top_triples(question)
        if self.use_filter:
            kept = self.filter_triples(question, candidates)
            if not kept and self.soft_fallback:
                kept = candidates                 # soft fallback: still use the graph
        else:
            kept = candidates                     # ablation: keep all 5 facts, no LLM call
        self.last_used_fallback = not kept        # True when no facts survived the filter
        dense_scores = self.dense.scores(question)

        if debug:
            print("\nStep 1, top facts:")
            for t, s in candidates:
                print(f"   {s:.3f}  {t}")
            print("Step 2, kept by the filter:", [t for t, _ in kept] or "NONE")
            if self.use_filter:
                print("   raw filter reply:", repr(self.last_filter_raw[:400]))

        # Step 3: fallback when nothing survives the filter
        if not kept:
            if debug:
                print("Step 3, no facts kept: using normal dense retrieval")
            top = np.argsort(-dense_scores)[:k]
            return [(self.corpus[i]["id"], float(dense_scores[i])) for i in top]

        # Step 4a: phrase seeds, each scored by the average score of its kept facts
        phrase_scores = {}
        for (s, _, o), score in kept:
            for ph in (s, o):
                phrase_scores.setdefault(ph, []).append(score)
        seeds = sorted(((ph, float(np.mean(v))) for ph, v in phrase_scores.items()),
                       key=lambda x: -x[1])[:MAX_PHRASE_SEEDS]

        reset = np.zeros(self.g.vcount())
        top_seed = max(score for _, score in seeds)
        for ph, score in seeds:
            i = self.node_index.get(f"phrase:{ph}")
            if i is not None:
                reset[i] = score / top_seed            # strongest seed = 1.0

        # Step 4b: passage seeds = dense scores scaled to [0, 1], times the weight factor
        p = np.clip(dense_scores, 0, None)
        reset[:self.n_passages] = p / p.max() * self.passage_weight

        if debug:
            print("Step 4, phrase seeds:", [(ph, round(s / top_seed, 3)) for ph, s in seeds])

        # Step 5: Personalized PageRank, then rank the passage nodes
        ppr = self.g.personalized_pagerank(damping=self.damping, reset=reset.tolist(),
                                           weights="weight", directed=False)
        passage_scores = np.array(ppr[:self.n_passages])
        top = np.argsort(-passage_scores)[:k]
        return [(self.corpus[i]["id"], float(passage_scores[i])) for i in top]

def show(retriever, results, gold):
    for pid, score in results:
        title = retriever.corpus[int(pid[1:])]["title"]
        mark = "GOLD" if pid in gold else "    "
        print(f"   {mark} {pid:>6}  {score:.4f}  {title}")


def main(n: int):
    retriever = HippoRAG2Retriever()
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)[:n]

    for q in questions:
        print("\n" + "=" * 70)
        print("Question:", q["question"])
        print("Gold passages:", q["gold_passage_ids"])

        hippo = retriever.retrieve(q["question"], k=5, debug=True)
        dense = retriever.dense.retrieve(q["question"], k=5)
        hippo_ids = [pid for pid, _ in hippo]
        dense_ids = [pid for pid, _ in dense]

        print(f"\nHippoRAG 2 top 5 (recall@5 = {recall_at_k(hippo_ids, q['gold_passage_ids']):.2f}):")
        show(retriever, hippo, q["gold_passage_ids"])
        print(f"Normal RAG top 5 (recall@5 = {recall_at_k(dense_ids, q['gold_passage_ids']):.2f}):")
        show(retriever, dense, q["gold_passage_ids"])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    main(n)