import hashlib
import json
from pathlib import Path
from dotenv import load_dotenv
import os

from langchain_openai import ChatOpenAI

load_dotenv() 

MODEL_NAME = "openai/gpt-oss-120b"
CACHE_DIR = Path("cache/llm")

_llm = None


def get_llm():
    """Create the OpenRouter client the first time it's needed."""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=MODEL_NAME,
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
            temperature=0,
            max_retries=6,
            timeout=60,
            extra_body={"reasoning": {"effort": "low"}},
        )
    return _llm
def _cache_path(prompt: str) -> Path:
    """Fingerprint (model + prompt) to get a unique filename."""
    key = hashlib.sha256((MODEL_NAME + "\n" + prompt).encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{key}.json"


def _to_text(content) -> str:
    """Gemini sometimes returns a list of parts instead of a string; join them."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)


def call_llm(prompt: str) -> str:
    """Ask Gemini, but reuse the saved answer if this exact prompt was asked before."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _cache_path(prompt)

    if path.exists():  # cache hit: free and instant
        with open(path, encoding="utf-8") as f:
            return json.load(f)["response"]

    reply = get_llm().invoke(prompt)  # cache miss: real API call
    text = _to_text(reply.content).strip()

    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_NAME, "prompt": prompt, "response": text},
                  f, ensure_ascii=False, indent=1)
    return text


if __name__ == "__main__":
    import time

    prompt = "In one sentence, what is a knowledge graph?"

    start = time.time()
    print(call_llm(prompt))
    print(f"First call:  {time.time() - start:.2f} seconds (real API call)")

    start = time.time()
    print(call_llm(prompt))
    print(f"Second call: {time.time() - start:.4f} seconds (from cache)")