import json
import re
import sys

from hipporag2.config import CACHE_DIR, CORPUS_PATH
from hipporag2.llm import call_llm

OUT_PATH = CACHE_DIR / "openie.json"

PROMPT = """Extract knowledge from the passage below as a JSON object with two keys.

1. "entities": the named entities in the passage (people, places, organizations,
   dates, numbers, titles of works).
2. "triples": facts written as [subject, relation, object].
   - The subject and object must be SHORT names: preferably exactly as they
     appear in your entities list. Each triple must contain at least one,
     preferably two, of the entities.
   - Put extra details (scores, times, descriptions) into the relation, not
     the object. Write ["messi", "goal compared to goal of", "diego maradona"],
     NOT ["messi", "scored goal compared to", "diego maradona s goal of the century"].
   - The subject must be who or what actually did the action.
   - Keep relations short (e.g. "born in", "directed by", "located in").
   - Replace pronouns like "he" or "it" with the name they refer to.
   - Include every important fact in the passage.
Example
Passage:
Radio City
Radio City is India's first private FM radio station and was started on 3 July 2001.
It plays Hindi, English and regional songs.

Output:
{"entities": ["Radio City", "India", "3 July 2001", "Hindi", "English"],
 "triples": [["Radio City", "located in", "India"],
             ["Radio City", "is", "private FM radio station"],
             ["Radio City", "started on", "3 July 2001"],
             ["Radio City", "plays songs in", "Hindi"],
             ["Radio City", "plays songs in", "English"]]}

Now do the same for this passage. Reply with ONLY the JSON object, nothing else.

Passage:
<<PASSAGE>>"""


def normalize_phrase(s) -> str:
    """Lowercase, turn punctuation into spaces, squeeze spaces: 'S.O.B.' -> 's o b'."""
    s = re.sub(r"[^\w\s]", " ", str(s).lower())
    return " ".join(s.split())


def parse_json(text: str):
    """Pull the JSON object out of the model's reply, repairing a missing ending if needed."""
    start = text.find("{")
    if start == -1:
        return None

    # 1. Normal case: a complete object from the first "{" to the last "}"
    end = text.rfind("}")
    if end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # 2. Repair: the reply stopped just before its final brackets, so add them back
    body = text[start:].rstrip()
    for ending in ["}", "]}", "]]}"]:
        try:
            return json.loads(body + ending)
        except json.JSONDecodeError:
            continue
    return None

def extract(passage: dict) -> dict:
    """Run OpenIE on one passage and return cleaned entities and triples."""
    prompt = PROMPT.replace("<<PASSAGE>>", passage["title"] + "\n" + passage["text"])
    data = parse_json(call_llm(prompt))
    if not isinstance(data, dict):
        return {"entities": [], "triples": [], "ok": False}

    entities = sorted({normalize_phrase(e) for e in data.get("entities", []) if normalize_phrase(e)})

    triples = []
    for t in data.get("triples", []):
        if isinstance(t, list) and len(t) == 3:
            s, r, o = (normalize_phrase(x) for x in t)
            if s and r and o and [s, r, o] not in triples:
                triples.append([s, r, o])

    return {"entities": entities, "triples": triples, "ok": True}


def save(results: dict):
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


def main(n: int):
    with open(CORPUS_PATH, encoding="utf-8") as f:
        corpus = json.load(f)[:n]

    results = {}
    if OUT_PATH.exists():  # resume: keep what's already done
        with open(OUT_PATH, encoding="utf-8") as f:
            results = json.load(f)

    for i, p in enumerate(corpus):
        if p["id"] in results and results[p["id"]]["ok"]:
            continue  # already extracted successfully
        try:
            results[p["id"]] = extract(p)
        except Exception as e:  # e.g. the daily limit: save progress and stop cleanly
            print(f"\nStopped at passage {i}: {e}")
            break
        print(f"[{i + 1}/{len(corpus)}] {p['id']}: {len(results[p['id']]['triples'])} triples")
        if len(results) % 25 == 0:
            save(results)
    save(results)

    # Summary
    done = [results[p["id"]] for p in corpus if p["id"] in results]
    failed = sum(1 for r in done if not r["ok"])
    triples = [t for r in done for t in r["triples"]]
    phrases = {x for t in triples for x in (t[0], t[2])}
    print(f"\nPassages done: {len(done)}/{len(corpus)}  (failed to parse: {failed})")
    print(f"Triples: {len(triples)}  (avg {len(triples) / max(len(done), 1):.1f} per passage)")
    print(f"Unique phrases: {len(phrases)}")
    linked = sum(1 for r in done for t in r["triples"]
                 for x in (t[0], t[2]) if x in r["entities"])
    print(f"Subjects/objects that are entities: {linked / max(2 * len(triples), 1):.0%}")
    
    # For small test runs, show everything so you can check it by eye
    if n <= 10:
        for p in corpus:
            r = results.get(p["id"])
            if r:
                print(f"\n=== {p['id']} | {p['title']} ===")
                print(p["text"][:300], "...")
                print("Entities:", r["entities"])
                for t in r["triples"]:
                    print("  ", t)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    main(n)