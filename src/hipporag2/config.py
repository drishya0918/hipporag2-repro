from pathlib import Path

DATASET = "small"

if DATASET == "full":
    DATA_DIR = Path("data/processed")
else:
    DATA_DIR = Path("data/processed_small")

CORPUS_PATH = DATA_DIR / "corpus.json"
QUESTIONS_PATH = DATA_DIR / "questions.json"
CACHE_DIR = Path("cache") / DATASET     
RESULTS_DIR = Path("results") / DATASET 