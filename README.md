Built as a learning project to explore the retrieval-precision/generation-groundedness tradeoffs in RAG.

# RAG Demo — PDF Question Answering

A minimal retrieval-augmented generation (RAG) pipeline that answers questions
about a PDF using OpenAI embeddings, ChromaDB for vector storage, and
OpenAI chat models for generation. Built deliberately without LangChain or
LlamaIndex to expose the primitives.

The repo is structured as a short, readable codebase plus a written record of
the experiments I ran to understand its failure modes — the findings section
is the point, not the code.

## What it does

```
                ┌─────────────┐
   PDF  ───►    │  ingest.py  │  ───►  ChromaDB (persistent, on-disk)
                └─────────────┘            ▲
                                           │ top-K similar chunks
                ┌─────────────┐            │
 question ──►   │   ask.py    │  ─────────►│
                └─────────────┘            │
                       │                   │
                       ▼                   │
                 OpenAI chat ◄─────────────┘
                       │
                       ▼
                  answer + cited sources
```

1. `ingest.py` reads PDFs from `data/`, chunks them by character window
   (with overlap), embeds each chunk with `text-embedding-3-small`, and
   stores chunks + vectors + metadata in a persistent ChromaDB collection.
2. `ask.py` opens the same collection, embeds an incoming question, retrieves
   the top-K most similar chunks, builds a grounded prompt, and asks
   `gpt-4o-mini` to answer using only that context. Answers cite sources by
   filename and chunk index.

## Quickstart

Requires Python 3.10+ and an OpenAI API key with billing enabled.

```bash
git clone <https://github.com/BerlynDev/rag-from-primitives>
cd rag-from-primitives

python3 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env              # then edit .env and set OPENAI_API_KEY
mkdir -p data && cp <book.pdf> data/

python ingest.py                  # one-time per corpus change
python ask.py                     # interactive question loop
```

Cost: embedding a 50-page PDF is roughly one cent. Each query costs a fraction
of a cent.

## Project layout

```
ingest.py          # PDF → chunks → embeddings → ChromaDB
ask.py             # question → embedding → retrieval → grounded answer
requirements.txt
.env.example       # template for OPENAI_API_KEY
.gitignore         # excludes .env, .venv/, chroma_db/
data/              # drop PDFs here (gitignored content)
chroma_db/         # auto-created persistent vector store (gitignored)
```

## Design choices

| Decision | Choice | Rationale |
|---|---|---|
| Framework | None (raw OpenAI + chromadb + pypdf) | Builds intuition; framework abstractions hide where failures originate |
| Embedding model | `text-embedding-3-small` (1536-d) | Cheap, sufficient quality for a demo; one call cost is negligible |
| Chat model | `gpt-4o-mini`, `temperature=0` | Fast, inexpensive, near-deterministic for grounded Q&A |
| Chunking | Character window, default 800/100 overlap | Simple, no extra tokenizer dependency; structure-agnostic |
| Vector store | ChromaDB `PersistentClient` | Persists to disk so ingest is one-time; SQLite-backed, no server |
| Ingestion strategy | Wipe and rebuild collection each run | Deterministic during iteration; production would use content-hashed upserts |
| Embedding batching | 64 chunks per API call | Reduces request overhead and rate-limit pressure |
| Top-K | 4 by default | Balances recall against prompt size and signal dilution |
| Citation | Inline `[source: file, chunk: N]` + printed source list | Two layers of traceability per answer |

## Findings — what I learned by measuring this thing

I asked the same set of questions across three parameter sweeps. The results
made the tradeoffs concrete.

### 1. Chunk size has a sweet spot, and it's structure-dependent

| Chunk size | "Clean monitor for each dialysis?" | "What is recommendation #1?" |
|---|---|---|
| 400 chars | answered correctly | answered correctly |
| 800 chars | refused ("I don't know") | answered correctly |
| 1500 chars | answered correctly | **refused** |

At 1500 chars, the header `"Recommendation #1:"` was split off from its
content, so retrieval pulled the consequence of the recommendation but missed
the label. Larger chunks aren't strictly better or worse — they slice across
structurally meaningful boundaries (headings, list items, table rows) more
often. The doc here is a reference manual full of short structured items,
which is exactly the kind of corpus that favors smaller chunks.

### 2. Embedding retrieval is brittle to surface-form changes in the query

Three independent perturbations of the *same intended question* shifted
retrieval enough to change the answer:

- adding/removing a trailing `?`
- a one-character typo (`recomendation` vs `recommendation`)

In one case the answer-bearing chunk was at rank 4 (inside the K=4 window)
without the `?` and rank 6 with the `?`. The model wasn't wrong — it correctly
refused when not shown the evidence. The retrieval system was wrong.

Raising K from 4 to 6 made the system stable on the punctuation perturbation,
but the answer chunk still sat at the bottom of the K=6 window — slack rather
than robustness. The principled fixes are hybrid search (BM25 + vector) and
reranking with a cross-encoder, neither of which are implemented here.

### 3. Prompt strictness trades groundedness for helpfulness — and citations

The default system prompt instructs the model to answer "strictly using the
provided context." A looser variant (`synthesize across the context when the
answer is reasonably implied`) made the model more useful on borderline
queries — it could answer "should I clean the monitor?" from chunks that
mention cleaning surfaces, even when the literal "Clean the monitor"
instruction wasn't retrieved.

The cost showed up as **citation hallucination**: with the looser prompt,
the model cited a chunk number that was not in the retrieved set. The
synthesis was reasonable; the citation was invented. In a medical reference
doc, an invented citation is more dangerous than an "I don't know."

There is no universally correct point on this lever. Stricter prompts are
right for high-stakes references; looser prompts are right for casual
assistants. Real systems often validate that cited chunks exist in the
retrieved set as a post-processing step.

### Cross-cutting observations

- Low embedding distance does not imply correct answer. Topically-similar
  chunks can outrank the chunk that actually contains the fact.
- `temperature=0` is near-deterministic, not deterministic. Single-query
  evaluation is unreliable; aggregate eval sets are required to draw real
  conclusions.
- Distance magnitude is itself a usable signal — off-topic queries cluster
  at distances roughly 2x higher than on-topic ones in this corpus, which
  could power a cheap "refuse before invoking the LLM" gate.

## Known limitations

- PDF extraction via `pypdf` does not handle scanned/image PDFs (needs OCR),
  and produces noisy output on multi-column or table-heavy layouts.
- Single-collection design; no per-document or per-user namespacing.
- No retry/backoff on OpenAI API calls.
- Wipe-and-rebuild ingestion is fine for a demo but wasteful at scale;
  production would use content-hashed IDs and upsert.

## What I would build next, in order

1. **Distance-threshold early refusal** — five lines. If best retrieval
   distance exceeds a threshold, refuse before calling the chat model.
2. **Hybrid retrieval (BM25 + vector, reciprocal rank fusion)** — directly
   addresses the surface-form brittleness measured above. Catches exact-token
   matches that pure embeddings smudge.
3. **Cross-encoder reranker** — retrieve K=20 cheaply, rerank to K=4
   precisely. Higher recall and precision than tuning K alone.
4. **A small evaluation harness** — a list of (question, expected source
   chunk) pairs and a script that measures retrieval recall@K and answer
   correctness across config changes, so the experiments above can be run
   automatically rather than by hand.
5. **Streaming responses** — token-by-token output via the OpenAI streaming
   API for better perceived latency in a UI.