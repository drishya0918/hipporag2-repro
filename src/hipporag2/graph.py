import json
import random

import igraph as ig
import numpy as np

from hipporag2.config import CACHE_DIR, CORPUS_PATH
from hipporag2.embed import embed_texts

OPENIE_PATH = CACHE_DIR / "openie.json"
GRAPH_DIR = CACHE_DIR / "graph"

SYNONYM_THRESHOLD = 0.9   # paper used 0.8 with NV-Embed-v2; 0.9 suits our smaller bge-small model
SYNONYM_TOP_K = 100       # compare each phrase only with its 100 most similar phrases
LINK_ENTITIES = True      # our addition: also link each passage to its entity list


def load_inputs():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)
    with open(OPENIE_PATH, encoding="utf-8") as f:
        openie = json.load(f)
    return corpus, openie


def collect(corpus, openie):
    """Gather unique phrases, unique triples, and which phrases each passage contains."""
    phrases, triples, seen = set(), [], set()
    passage_phrases = {}
    for p in corpus:
        r = openie.get(p["id"])
        if r is None:  # not extracted yet
            continue
        own = set()
        for s, rel, o in r["triples"]:
            own.update([s, o])
            if (s, rel, o) not in seen:
                seen.add((s, rel, o))
                triples.append([s, rel, o])
        if LINK_ENTITIES:
            own.update(r["entities"])
        phrases.update(own)
        passage_phrases[p["id"]] = own
    return sorted(phrases), triples, passage_phrases
def has_digit(phrase: str) -> bool:
    """Dates and numbers are exact values: never link them as synonyms."""
    return any(ch.isdigit() for ch in phrase)

def find_synonyms(phrases, phrase_vecs):
    """Return {(a, b): similarity} for phrase pairs with cosine similarity >= threshold."""
    pairs = {}
    for start in range(0, len(phrase_vecs), 1000):  # 1,000 rows at a time saves memory
        sims = phrase_vecs[start:start + 1000] @ phrase_vecs.T
        for i, row in enumerate(sims):
            a = start + i
            if has_digit(phrases[a]):
                continue
            for b in np.argsort(-row)[:SYNONYM_TOP_K + 1]:
                b = int(b)
                if b != a and row[b] >= SYNONYM_THRESHOLD and not has_digit(phrases[b]):
                    pairs[(min(a, b), max(a, b))] = float(row[b])
    return pairs

def build_graph(corpus, phrases, triples, passage_phrases, synonyms):
    names = [f"passage:{p['id']}" for p in corpus] + [f"phrase:{x}" for x in phrases]
    index = {name: i for i, name in enumerate(names)}
    edges = {}  # (u, v) -> (weight, kind)

    def add(u, v, weight, kind):
        key = (min(u, v), max(u, v))
        if key not in edges or weight > edges[key][0]:
            edges[key] = (weight, kind)

    for s, _, o in triples:
        if s != o:
            add(index[f"phrase:{s}"], index[f"phrase:{o}"], 1.0, "relation")
    for pid, own in passage_phrases.items():
        for x in own:
            add(index[f"passage:{pid}"], index[f"phrase:{x}"], 1.0, "context")
    offset = len(corpus)  # phrase nodes come after all passage nodes
    for (a, b), sim in synonyms.items():
        add(offset + a, offset + b, sim, "synonym")

    g = ig.Graph(n=len(names), edges=list(edges.keys()), directed=False)
    g.vs["name"] = names
    g.vs["kind"] = ["passage"] * len(corpus) + ["phrase"] * len(phrases)
    g.es["weight"] = [w for w, _ in edges.values()]
    g.es["kind"] = [k for _, k in edges.values()]
    return g


def report(g, phrases, synonyms):
    kinds = g.vs["kind"]
    print(f"\nNodes: {g.vcount()}  ({kinds.count('passage')} passages, {kinds.count('phrase')} phrases)")
    for kind in ["relation", "context", "synonym"]:
        print(f"  {kind} edges: {g.es['kind'].count(kind)}")
    isolated = sum(1 for v in g.vs if v["kind"] == "passage" and v.degree() == 0)
    print(f"Passages with no edges (not extracted yet): {isolated}")

    print("\n10 random synonym pairs (check they really mean the same thing):")
    random.seed(0)
    sample = random.sample(sorted(synonyms.items()), min(10, len(synonyms)))
    for (a, b), sim in sample:
        print(f"  {sim:.2f}  {phrases[a]}  <->  {phrases[b]}")

    print("\nPassages linked to 'diego maradona':")
    try:
        v = g.vs.find(name="phrase:diego maradona")
        print("  ", sorted(g.vs[n]["name"] for n in g.neighbors(v) if g.vs[n]["kind"] == "passage"))
    except ValueError:
        print("   (no 'diego maradona' node yet)")


def main():
    corpus, openie = load_inputs()
    phrases, triples, passage_phrases = collect(corpus, openie)
    print(f"Passages with facts: {len(passage_phrases)}/{len(corpus)}")
    print(f"Unique phrases: {len(phrases)}   Unique triples: {len(triples)}")

    print("Embedding phrases...")
    phrase_vecs = embed_texts(phrases, show_progress=True)
    synonyms = find_synonyms(phrases ,phrase_vecs)

    g = build_graph(corpus, phrases, triples, passage_phrases, synonyms)

    print("Embedding triples...")
    triple_vecs = embed_texts([" ".join(t) for t in triples], show_progress=True)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    g.write_pickle(str(GRAPH_DIR / "graph.pkl"))
    with open(GRAPH_DIR / "triples.json", "w", encoding="utf-8") as f:
        json.dump(triples, f, ensure_ascii=False)
    np.save(GRAPH_DIR / "triple_embeddings.npy", triple_vecs)

    report(g, phrases, synonyms)


if __name__ == "__main__":
    main()