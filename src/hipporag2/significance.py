import json
import sys

import numpy as np

from hipporag2.config import RESULTS_DIR

METRICS = {"recall@2": "recall@2", "recall@5": "recall@5", "EM": "em", "F1": "f1"}
N_RESAMPLES = 10_000


def load_records(method: str, n: int) -> dict:
    with open(RESULTS_DIR / f"{method}_n{n}.json", encoding="utf-8") as f:
        return {r["id"]: r for r in json.load(f)["records"]}


def main(method_a: str, method_b: str, n: int):
    a, b = load_records(method_a, n), load_records(method_b, n)
    ids = sorted(a)
    if set(ids) != set(b):
        raise ValueError("The two result files contain different questions")

    rng = np.random.default_rng(0)  # fixed seed: same numbers every run
    picks = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))

    print(f"Paired bootstrap: {method_b} minus {method_a}, "
          f"{len(ids)} questions, {N_RESAMPLES:,} resamples\n")
    print(f"{'Metric':<10}{'Gain':>8}{'95% CI':>22}{'P(gain<=0)':>13}{'Better':>8}{'Worse':>7}")

    for name, key in METRICS.items():
        diff = np.array([b[i][key] - a[i][key] for i in ids])  # per-question gain
        boot = diff[picks].mean(axis=1)                         # 10,000 pretend gains
        low, high = np.percentile(boot, [2.5, 97.5])
        p_no_gain = float((boot <= 0).mean())
        print(f"{name:<10}{diff.mean():>+8.3f}   [{low:+.3f}, {high:+.3f}]"
              f"{p_no_gain:>13.4f}{int((diff > 0).sum()):>8}{int((diff < 0).sum()):>7}")


if __name__ == "__main__":
    method_a, method_b = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    main(method_a, method_b, n)