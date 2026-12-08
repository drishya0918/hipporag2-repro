import json
from huggingface_hub import list_repo_files, hf_hub_download

REPO = "osunlp/HippoRAG_2"

files = list_repo_files(REPO, repo_type="dataset")
print("Files in the repo:")
for f in files:
    print("  ", f)

q_path = hf_hub_download(REPO, "musique.json", repo_type="dataset", local_dir="data")
c_path = hf_hub_download(REPO, "musique_corpus.json", repo_type="dataset", local_dir="data")

with open(q_path, encoding="utf-8") as f:
    questions = json.load(f)
with open(c_path, encoding="utf-8") as f:
    corpus = json.load(f)

print("\nNumber of questions:", len(questions))
print("Number of passages:", len(corpus))

print("\nKeys in one question:", list(questions[0].keys()))
print("Keys in one passage:", list(corpus[0].keys()))

print("\nFirst question:", questions[0].get("question"))
print("Its answer:", questions[0].get("answer"))

print("\nFirst passage title:", corpus[0].get("title"))
print("First passage text:", corpus[0].get("text", "")[:300], "...")
q = questions[0]

print("\n--- Paragraphs attached to question 0 ---")
print("How many:", len(q["paragraphs"]))
print("Keys in one paragraph:", list(q["paragraphs"][0].keys()))
for p in q["paragraphs"]:
    print(p.get("is_supporting"), "|", p.get("title"))

print("\n--- Question decomposition (the hops) ---")
for hop in q["question_decomposition"]:
    print(hop)

print("\nAnswer aliases:", q["answer_aliases"])
print("All answerable?", all(x["answerable"] for x in questions))