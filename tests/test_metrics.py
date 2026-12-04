from hipporag2.metrics import normalize_answer, exact_match, f1_score, recall_at_k


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"


def test_exact_match():
    assert exact_match("june 1982", ["June 1982"]) == 1.0
    assert exact_match("1982", ["June 1982"]) == 0.0


def test_exact_match_uses_aliases():
    assert exact_match("USA", ["United States", "USA"]) == 1.0


def test_f1_partial_credit():
    # "1982" vs "june 1982": precision 1, recall 0.5 -> F1 = 2/3
    assert abs(f1_score("1982", ["June 1982"]) - 2 / 3) < 1e-9


def test_f1_no_overlap():
    assert f1_score("Paris", ["June 1982"]) == 0.0


def test_recall_at_k():
    retrieved = ["p1", "p9", "p2", "p7", "p3"]
    assert recall_at_k(retrieved, ["p1", "p2"], k=5) == 1.0
    assert recall_at_k(retrieved, ["p1", "p2"], k=1) == 0.5
    assert recall_at_k(retrieved, ["p4"], k=5) == 0.0