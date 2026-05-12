"""Query the Chroma collection built by ingest.py."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
import chromadb

ROOT = Path(__file__).parent
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "documents"

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TOP_K = 4

SYSTEM_PROMPT = """You answer questions using the provided context.
- Synthesize across the context to answer when the answer is reasonably implied.
- If the context is clearly insufficient, say "I don't know based on the provided documents."
- Always cite sources inline like [source: filename, chunk: N]."""


def embed_query(client: OpenAI, text: str) -> list[float]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def retrieve(collection, query_vec: list[float], k: int):
    results = collection.query(query_embeddings=[query_vec], n_results=k)
    return list(zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ))


def build_user_prompt(question: str, hits) -> str:
    blocks = []
    for i, (doc, meta, _dist) in enumerate(hits, 1):
        blocks.append(
            f"[{i}] source: {meta['source']}, chunk: {meta['chunk_index']}\n{doc}"
        )
    context = "\n\n---\n\n".join(blocks)
    return f"Context:\n\n{context}\n\nQuestion: {question}"


def answer(client: OpenAI, question: str, hits) -> str:
    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, hits)},
        ],
    )
    return resp.choices[0].message.content


def main() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("Missing OPENAI_API_KEY.")
    if not CHROMA_DIR.exists():
        sys.exit("No chroma_db/ found. Run `python ingest.py` first.")

    client = OpenAI()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma.get_collection(COLLECTION)

    print(f"Loaded '{COLLECTION}' with {collection.count()} chunks.")
    print("Ask a question (empty line or Ctrl+C to quit).\n")

    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break

        qvec = embed_query(client, question)
        hits = retrieve(collection, qvec, TOP_K)

        print()
        print(answer(client, question, hits))
        print("\nSources:")
        for i, (doc, meta, dist) in enumerate(hits, 1):
            preview = doc[:120].replace("\n", " ")
            print(f"  [{i}] {meta['source']} chunk {meta['chunk_index']}  (distance={dist:.3f})")
            print(f"      {preview}...")
        print()


if __name__ == "__main__":
    main()