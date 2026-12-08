import igraph as ig

# Our toy graph: 5 phrase nodes + 3 passage nodes
P1 = "PASSAGE p1: Messi's goal compared to Maradona's"
P2 = "PASSAGE p2: Maradona signed by Barcelona in June 1982"
P3 = "PASSAGE p3: How volcanoes form"

names = ["messi", "maradona", "june 1982", "volcano", "lava", P1, P2, P3]

edges = [
    # relation edges (from triples)
    ("messi", "maradona"),
    ("maradona", "june 1982"),
    ("volcano", "lava"),
    # context edges (passage "contains" phrase)
    (P1, "messi"), (P1, "maradona"),
    (P2, "maradona"), (P2, "june 1982"),
    (P3, "volcano"), (P3, "lava"),
]

g = ig.Graph()
g.add_vertices(names)
g.add_edges(edges)


def run_ppr(title: str, seeds: dict, damping: float = 0.5):
    """seeds: {node name: starting weight}. All other nodes start at 0."""
    reset = [seeds.get(name, 0.0) for name in names]
    scores = g.personalized_pagerank(damping=damping, reset=reset)
    print(f"\n=== {title} ===")
    for name, score in sorted(zip(names, scores), key=lambda x: -x[1]):
        print(f"  {score:.3f}  {name}")


run_ppr("Seed: messi", {"messi": 1.0})
run_ppr("Seed: volcano", {"volcano": 1.0})
run_ppr("Seed: messi, damping 0.85 (walks further)", {"messi": 1.0}, damping=0.85)