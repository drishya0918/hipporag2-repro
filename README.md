# HippoRAG 2 Reproduction: Graph-Based Retrieval for Multi-Hop QA

A from-scratch reproduction of **HippoRAG 2** ([Gutiérrez et al., ICML 2025](https://arxiv.org/abs/2502.14802)), a retrieval method that builds a knowledge graph from documents and uses Personalized PageRank to find passages that standard RAG misses on multi-hop questions.

**Headline result:** on MuSiQue multi-hop questions, HippoRAG 2 significantly outperforms standard dense retrieval, and the gain **replicates on a held-out question set** (recall@5 +5.1, EM +11.0, F1 +9.8 points; paired bootstrap, p < 0.02).

📄 **Technical report:** [HippoRAG2_reproduction_report.pdf](report/HippoRAG2_reproduction_report.pdf) (3 pages: method, results, analysis)

---

## Why multi-hop retrieval is hard

> *"What county is Erik Hort's birthplace a part of?"*

- Passage A: Erik Hort was born in **Montebello, New York**.
- Passage B: Montebello is in **Rockland County**.

Standard RAG finds passage A (it mentions Erik Hort) but misses passage B, which never mentions him. HippoRAG 2 extracts facts like `(erik hort, born in, montebello new york)`, links them in a graph, and walks from Erik Hort to Montebello, retrieving **both** passages. This exact example works in this implementation (recall@5: 0.50 → 1.00).

## Method

**Offline indexing**
1. An LLM extracts entities and `(subject, relation, object)` triples from every passage.
2. A knowledge graph is built with phrase nodes, passage nodes, relation edges, context edges (passage ↔ its phrases) and synonym edges (embedding similarity).

**Online retrieval**
1. Match the question to its 5 most similar facts.
2. An LLM filter ("recognition memory") keeps only the relevant facts.
3. Phrases from those facts, plus all passages (weighted × 0.05), become PageRank seeds.
4. Personalized PageRank ranks passages; the top 5 go to the QA reader.
5. If the filter keeps no facts, fall back to dense retrieval.

## Results

### Main comparison

Development set = MuSiQue questions 1–100 (used for debugging and design decisions).
**Held-out set = questions 101–200, with no tuning of any kind.**

| Split | Method | Recall@2 | Recall@5 | EM | F1 |
|---|---|---|---|---|---|
| Development | Dense retrieval | 0.395 | 0.563 | 0.300 | 0.406 |
| Development | **HippoRAG 2** | **0.483** | **0.628** | **0.410** | **0.516** |
| **Held-out** | Dense retrieval | 0.412 | 0.573 | 0.290 | 0.417 |
| **Held-out** | **HippoRAG 2** | **0.483** | **0.624** | **0.400** | **0.516** |

### Statistical significance (HippoRAG 2 minus dense, paired bootstrap, 10,000 resamples)

| Split | Metric | Gain | 95% CI | P(gain ≤ 0) |
|---|---|---|---|---|
| Development | Recall@5 | +6.5 | [+1.8, +11.3] | 0.003 |
| Development | EM | +11.0 | [+3.0, +19.0] | 0.004 |
| Development | F1 | +11.0 | [+4.6, +18.1] | < 0.001 |
| **Held-out** | Recall@5 | **+5.1** | [+0.3, +9.8] | **0.017** |
| **Held-out** | EM | **+11.0** | [+4.0, +19.0] | **0.002** |
| **Held-out** | F1 | **+9.8** | [+3.7, +16.4] | **0.001** |

For context, the original paper reports a +5.0 recall@5 gain on MuSiQue over its strongest dense retriever (69.7 → 74.7), with a much larger corpus and models.

### Recall@5 by number of hops

| Split | Method | 2-hop | 3-hop | 4-hop |
|---|---|---|---|---|
| Development | Dense | 0.635 | 0.544 | 0.432 |
| Development | HippoRAG 2 | **0.760** | 0.544 | 0.455 |
| Held-out | Dense | 0.673 | 0.512 | 0.353 |
| Held-out | HippoRAG 2 | **0.773** | 0.488 | 0.368 |

### Ablations and variants

| Variant | Recall@2 | Recall@5 | EM | F1 | Fallback |
|---|---|---|---|---|---|
| HippoRAG 2 (default, dev) | 0.483 | 0.628 | 0.410 | 0.516 | 45% |
| No triple filter (dev) | 0.447 | 0.635 | 0.430 | 0.534 | 0% |
| Passage weight 0.01 (dev) | 0.485 | 0.619 | 0.420 | 0.512 | 45% |
| Passage weight 0.1 (dev) | 0.478 | 0.629 | 0.450 | 0.531 | 45% |
| Passage weight 0.3 (dev) | 0.474 | 0.623 | 0.420 | 0.510 | 45% |
| Soft fallback (dev) | 0.493 | 0.662 | 0.450 | 0.562 | 0% |
| Soft fallback (held-out) | 0.480 | 0.632 | 0.400 | 0.518 | 0% |

## Key findings

1. **The reproduction holds.** HippoRAG 2 beats dense retrieval on every metric, and the gain replicates on unseen questions with almost the same size.
2. **Gains concentrate on 2-hop questions.** In both splits, nearly all the improvement comes from 2-hop questions (+12.5 and +10.0 points); 3- and 4-hop questions show no reliable change (between −2.4 and +2.3). A single PageRank walk reliably bridges one hop, but its signal fades over longer chains.
3. **The triple filter has little net effect.** Removing it made no significant difference (recall@5 +0.7, not significant), though recall@2 trended lower without it (−3.7), suggesting the filter mainly sharpens the top of the ranking. Its cost: it rejected all facts on 33–45% of questions, forcing a fallback to dense retrieval.
4. **The method is robust to the passage weight.** Recall@5 stayed within about 1 point across weights 0.01–0.3, consistent with the paper's choice of 0.05.
5. **A negative result.** A "soft fallback" variant (use unfiltered facts instead of dense retrieval when the filter keeps nothing) looked promising on the development set (+3.4 recall@5, p = 0.07) but **did not replicate on the held-out set** (+0.7, p = 0.37). It is therefore not claimed as an improvement. This is a reminder of why held-out evaluation matters.

## Setup and differences from the paper

| | Paper | This reproduction |
|---|---|---|
| Corpus | 11,656 passages (1,000 questions) | 1,751 (dev) / 1,836 (held-out) passages: each question's 20 attached passages |
| Questions | 1,000 | 100 dev + 100 held-out |
| Embedding model | NV-Embed-v2 (7B) | `BAAI/bge-small-en-v1.5` (33M), run locally |
| LLM | Llama-3.3-70B-Instruct | `openai/gpt-oss-120b` (low reasoning effort) |
| LLM hosting | Self-hosted | Same model weights served by Groq (early runs) and OpenRouter (later runs); cached replies reused across both |
| Fact extraction | Two LLM calls (NER, then triples) | One combined call per passage |
| Passage–phrase links | Triple phrases only | Triple phrases **plus** each passage's entity list |
| Synonym threshold | 0.8 | 0.9, and no synonym edges between numbers/dates (recalibrated for the smaller embedding model) |
| Triple-filter prompt | DSPy-optimised prompt | Hand-written prompt with few-shot examples |
| QA reader prompt | HippoRAG's reading prompt | Own prompt: answer from the passages only, short final answer, never refuse |
| Seed weights | As described in the paper | Phrase and passage scores each divided by their maximum (our reading of the paper's description) |

All other settings follow the paper: top-5 candidate triples, up to 4 kept, up to 5 phrase seeds, passage weight 0.05, PPR damping 0.5, top-5 passages to the reader.

## Repository structure

```
src/hipporag2/
├── config.py        # which dataset to use (small / heldout / full)
├── data.py          # load MuSiQue, link questions to gold passages
├── make_small.py    # build a dataset from a range of questions
├── metrics.py       # recall@k, exact match, F1
├── embed.py         # passage/phrase/triple embeddings (cached)
├── llm.py           # single cached entry point for all LLM calls
├── retrieve.py      # dense retrieval baseline
├── openie.py        # LLM fact (triple) extraction
├── graph.py         # knowledge-graph construction
├── hipporag.py      # HippoRAG 2 online retrieval
├── qa.py            # QA reader (shared by all methods)
├── evaluate.py      # run any method and compare results
└── significance.py  # paired bootstrap significance test
tests/test_metrics.py
scripts/             # helper and learning scripts (data download, toy PageRank, debugging)
results/             # all result files and comparison tables
```

## How to run

```bash
pip install -r requirements.txt
pip install -e .
# add OPENROUTER_API_KEY=... to a .env file

python scripts/explore_data.py                             # download MuSiQue (HippoRAG 2 authors' release)
python src/hipporag2/make_small.py 0 100 data/processed_small
python src/hipporag2/embed.py
python src/hipporag2/openie.py 5000                        # fact extraction
python src/hipporag2/graph.py
python src/hipporag2/evaluate.py dense 100
python src/hipporag2/evaluate.py hipporag 100
python src/hipporag2/evaluate.py compare 100 dense hipporag
python src/hipporag2/significance.py dense hipporag 100
```

Set `DATASET` in `config.py` to `"small"` or `"heldout"`. Every LLM call is cached locally (`cache/`, not committed), so reruns on the same machine are free.

## Engineering notes: problems found and fixed

| Problem | How it showed up | Fix |
|---|---|---|
| Duplicate passage titles | Seven different passages titled "FC Barcelona" | Identify passages by title **and** text, not title alone |
| Knowledge leakage | EM 0.80 with recall@5 0.30: the LLM answered from memory | QA prompt restricted to the passages; recall@5 treated as the primary metric |
| Over-strict triple filter | Filter rejected every fact, even the correct first-hop fact | Rewrote the prompt: a fact only needs to help with one reasoning step |
| Truncated LLM JSON | 292 of 1,751 extractions unreadable (missing closing brackets) | Parser repairs a missing ending; re-parsed from cache with zero new API calls (292 → 1 failure) |
| False synonym edges | Half of sampled "synonyms" wrong (e.g. different dates) at threshold 0.8 | Threshold raised to 0.9; numbers and dates excluded from synonym edges |
| Long, unlinked phrases | `diego maradona goal of the century` did not connect to `diego maradona` | Passages also linked to their extracted entity list |
| Hanging API requests | Extraction froze mid-run | 60-second timeout with automatic retries |
| API quotas | Free tiers allowed 20–1,000 calls/day; a model was retired | One cached LLM entry point (`llm.py`), so switching providers was a one-line change and no work was ever repeated |

## Limitations

- **Small samples:** 100 questions per split gives wide confidence intervals. The gains are significant, but their exact size is uncertain.
- **Smaller corpus:** each question's own 20 passages rather than the full 11,656-passage corpus, which makes retrieval easier for both methods.
- **Knowledge leakage:** the LLM sometimes answers from memory (e.g. correct answers with recall@5 = 0), so recall is the cleanest retrieval metric.
- **Extraction noise:** some triples use long phrases instead of clean entity names, which weakens graph links; 5 of about 3,600 passages failed extraction.

## Acknowledgements

Method and data from **HippoRAG 2**: Gutiérrez, Shu, Qi, Zhou and Su, *From RAG to Memory: Non-Parametric Continual Learning for Large Language Models*, ICML 2025. [Paper](https://arxiv.org/abs/2502.14802) · [Official code](https://github.com/OSU-NLP-Group/HippoRAG)

This is an independent re-implementation for learning and research purposes.