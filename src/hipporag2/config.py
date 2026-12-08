from pathlib import Path

# Which dataset the whole project uses: "small", "heldout" or "full"
DATASET = "heldout"

DATA_DIRS = {
    "full": Path("data/processed"),            # all 1,000 questions, 11,656 passages
    "small": Path("data/processed_small"),     # questions 1-100 (development set)
    "heldout": Path("data/processed_heldout"), # questions 101-200 (unseen test set)
}
DATA_DIR = DATA_DIRS[DATASET]

CORPUS_PATH = DATA_DIR / "corpus.json"
QUESTIONS_PATH = DATA_DIR / "questions.json"
CACHE_DIR = Path("cache") / DATASET      # embeddings, facts and graph, kept separate per dataset
RESULTS_DIR = Path("results") / DATASET  # results kept separate per dataset