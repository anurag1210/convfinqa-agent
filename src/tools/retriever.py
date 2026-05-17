"""
Retriever module for ConvFinQA agent.

Handles two responsibilities:
1. Embedding — converts all financial document contexts into vector
   embeddings and stores them in ChromaDB. Runs once at startup.

2. Retrieval — given a user question, finds the most semantically
   similar document context using cosine similarity search.
   Runs on every question.

Why no chunking:
    Each ConvFinQA record is self-contained at approximately
    500-1000 tokens — within GPT-4o-mini context window.
    The dataset structure already provides natural document
    boundaries. Splitting further would break the relationship
    between pre_text, table and post_text.

Why text-embedding-3-small:
    Good balance of cost and quality for financial text.
    Same model used in FinSight with proven results.
"""

# Importing the necessary packages 

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from src.logger import get_logger
import os

logger=get_logger(__name__)

# Persist ChromaDB to disk so we don't re-embed on every run
CHROMA_PATH="chroma_db"


def get_vectorstore(records: list[dict]) -> Chroma:
    """Get vectorstore — load from disk if exists, embed if not.
    
    Avoids re-embedding on every run which costs API credits.
    """
    if os.path.exists(CHROMA_PATH):
        logger.info("Loading existing vectorstore from disk")
        return load_vectorstore()
    else:
        logger.info("No existing vectorstore found — embedding documents")
        return embed_documents(records)


def embed_documents(records: list[dict])-> Chroma:
    """Embed all records contexts into chromaDB vector store.

    Converts each record's context string into a vector embedding
    and stores it in ChromaDB for semantic similarity search.

    Each record is treated as one document — no chunking needed
    as ConvFinQA records are already natural document boundaries
    at approximately 500-1000 tokens each.

    Args:
        records: List of records from load_dataset()

    Returns:
        Chroma vectorstore ready for retrieval
    """

    logger.info(f"Embedding len{len(records)} records into ChromaDB")

    # Convert records to LangChain Document objects
    # Metadata stores the record ID for traceability

    documents = [
        Document(
            page_content=record["context"],
            metadata={"id": record["id"]}
        )
        for record in records
    ]

    # Use OpenAI text-embedding-3-small
    # Same model as FinSight — good balance of cost and quality
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Store in ChromaDB — persists to disk
    # So we only embed once, not on every run

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

    logger.info("Embedding complete — vectorstore ready")
    return vectorstore


def load_vectorstore() -> Chroma:
    """Load existing ChromaDB vectorstore from disk.

    Use this after first run to avoid re-embedding every time.
    Much faster than embed_documents() for subsequent runs.

    Returns:
        Chroma vectorstore loaded from disk
    """
    logger.info("Loading existing vectorstore from disk")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )


def retrieve(question: str, vectorstore: Chroma, k: int = 3) -> str:
    """Retrieve most relevant document context for a question.

    Uses semantic similarity search to find the document context
    most relevant to the question. Returns top k results merged
    into one context string.

    Args:
        question: The user's question
        vectorstore: ChromaDB vectorstore from embed_documents()
        k: Number of results to retrieve — default 3

    Returns:
        Combined context string from top k most relevant documents
    """
    logger.debug(f"Retrieving context for: {question}")

    # Semantic similarity search
    results = vectorstore.similarity_search(question, k=k)

    if not results:
        logger.warning("No relevant context found")
        return "No relevant context found"

    # Combine top k results into one context string
    context = "\n\n---\n\n".join([doc.page_content for doc in results])

    logger.debug(f"Retrieved {len(results)} documents")
    return context