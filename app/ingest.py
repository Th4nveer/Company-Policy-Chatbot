"""
Knowledge base ingestion script using Agno framework.

Reads all PDFs from the 'knowledge_base/' directory, chunks them,
generates embeddings via HuggingFace, and stores them in ChromaDB.

Usage:
    python app/ingest.py
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

from dotenv import load_dotenv

load_dotenv()

from agno.knowledge import Knowledge
from agno.knowledge.reader.pdf_reader import PDFReader
from agno.vectordb.chroma import ChromaDb
from agno.knowledge.embedder.huggingface import HuggingfaceCustomEmbedder

KB_FOLDER = "knowledge_base"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "company_policies"
EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def get_knowledge_base():
    """Create and return the Agno Knowledge instance.

    This is shared between ingest.py and main.py so the agent
    and the ingestion script use the same configuration.
    """
    return Knowledge(
        vector_db=ChromaDb(
            collection=COLLECTION_NAME,
            path=CHROMA_PATH,
            persistent_client=True,
            embedder=HuggingfaceCustomEmbedder(
                id=EMBED_MODEL_ID,
                api_key=os.environ.get("HF_TOKEN"),
            ),
        ),
        readers={"pdf": PDFReader(chunk=True, chunk_size=1000)},
    )


def run_ingestion():
    """Ingest all PDFs from the knowledge_base folder into ChromaDB."""
    if not os.path.exists(KB_FOLDER):
        print(f"Error: '{KB_FOLDER}' folder does not exist.")
        return

    pdf_files = [f for f in os.listdir(KB_FOLDER) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"The '{KB_FOLDER}' folder has no PDF files.")
        return

    print(f"Found {len(pdf_files)} PDF(s) to process:")
    for f in pdf_files:
        print(f"  - {f}")

    knowledge_base = get_knowledge_base()

    print("\nClearing existing data...")
    try:
        knowledge_base.remove_all_content()
    except Exception as e:
        print(f"Note: Could not clear existing data ({e}). Proceeding.")

    print("Ingesting documents (this may take a moment)...")
    knowledge_base.insert(path=KB_FOLDER)

    print("Ingestion complete. Data stored in ChromaDB.")


if __name__ == "__main__":
    run_ingestion()