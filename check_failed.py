import json

from hipporag2.config import CACHE_DIR, CORPUS_PATH
from hipporag2.llm import call_llm
from hipporag2.openie import PROMPT

with open(CORPUS_PATH, encoding="utf-8") as f:
    corpus = {p["id"]: p for p in json.load(f)}
with open(CACHE_DIR / "openie.json", encoding="utf-8") as f:
    results = json.load(f)

failed = [pid for pid, r in results.items() if not r["ok"]]


def cached_reply(pid):
    p = corpus[pid]
    return call_llm(PROMPT.replace("<<PASSAGE>>", p["title"] + "\n" + p["text"]))


replies = {pid: cached_reply(pid) for pid in failed}  # all from the cache: free
empty = [pid for pid, r in replies.items() if not r.strip()]

print("Failed passages:", len(failed))
print("  empty replies:    ", len(empty))
print("  non-empty replies:", len(failed) - len(empty))

for pid in [p for p in failed if p not in empty][:5]:
    r = replies[pid]
    print(f"\n=== {pid} | reply length: {len(r)} characters")
    print("START:", repr(r[:250]))
    print("END:  ", repr(r[-150:]))