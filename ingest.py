"""Read PDFs from data/, chunk them, embed each chunk, store in ChromaDB."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from pypdf import PdfReader
import chromadb

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "documents"

EMBED_MODEL = "text-embedding-3-small"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
EMBED_BATCH = 64


def load_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def embed_batch(client: OpenAI, texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [d.embedding for d in resp.data]


def main() -> None:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("Missing OPENAI_API_KEY (check your .env file).")

    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs found in {DATA_DIR}. Drop a .pdf in there and rerun.")

    client = OpenAI()
    chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Rebuild from scratch on every run — keeps the demo simple and deterministic.
    try:
        chroma.delete_collection(COLLECTION)
    except Exception:
        pass
    collection = chroma.create_collection(COLLECTION)

    total_chunks = 0
    for pdf in pdfs:
        print(f"Reading {pdf.name}...")
        text = load_pdf_text(pdf)
        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        print(f"  {len(chunks)} chunks, embedding...")

        ids, metadatas, embeddings, documents = [], [], [], []
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i : i + EMBED_BATCH]
            vectors = embed_batch(client, batch)
            for j, (chunk, vec) in enumerate(zip(batch, vectors)):
                ids.append(f"{pdf.stem}-{i + j}")
                metadatas.append({"source": pdf.name, "chunk_index": i + j})
                embeddings.append(vec)
                documents.append(chunk)
            print(f"  embedded {min(i + EMBED_BATCH, len(chunks))}/{len(chunks)}")

        collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents,
        )
        total_chunks += len(chunks)

    print(f"\nDone. Stored {total_chunks} chunks from {len(pdfs)} PDF(s) in '{COLLECTION}'.")


if __name__ == "__main__":
    main()