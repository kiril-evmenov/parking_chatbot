import time
from pathlib import Path
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from .config import DOCS_DIR, EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_DIR, K


def read_docs_from_disk() -> dict[str, str]:
    docs = {}
    for filepath in DOCS_DIR.glob("*.txt"):
        with open(filepath, "r", encoding="utf-8") as f:
            docs[filepath.stem] = f.read().strip()
    print(f"{len(docs)} static documents loaded")
    return docs


def get_device() -> str:
    import torch
    if torch.backends.mps.is_available(): return "mps"
    if torch.cuda.is_available(): return "cuda"
    return "cpu"


def docs_to_chunks(docs) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []

    for doc_name, content in docs.items():
        doc = Document(
            page_content=content,
            metadata={"source": doc_name}
        )
        chunks.extend(splitter.split_documents([doc]))

    print(f"Total documents : {len(docs)}")
    print(f"Total chunks    : {len(chunks)}")
    
    return chunks


def build_vector_store() -> Chroma:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': get_device()}, 
        encode_kwargs={'normalize_embeddings': True}
    )

    def embed_from_documents() -> Chroma:
        t0 = time.perf_counter()
        vector_store = Chroma.from_documents(
            documents=docs_to_chunks(read_docs_from_disk()),
            embedding=embeddings,
            collection_name="parking_static",
            persist_directory=CHROMA_DIR,
        )
        elapsed = time.perf_counter() - t0
        print(f"Embedded {vector_store._collection.count()} chunks in {elapsed:.1f}s")
        return vector_store

    chroma_path = Path(CHROMA_DIR)
    # Chroma always creates this sqlite file once a collection has actually been persisted. 
    chroma_db_file = chroma_path / "chroma.sqlite3"

    if not chroma_db_file.exists():
        print("Embedding documents locally and building ChromaDB...")
        return embed_from_documents()

    print("Loading existing ChromaDB (already embedded)...")
    vector_store = Chroma(
        collection_name="parking_static",
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )
    count = vector_store._collection.count()
    if count == 0:
        print("Existing ChromaDB has no records; rebuilding from documents...")
        return embed_from_documents()

    print(f"Loaded {count} chunks from disk")
    return vector_store


def get_retriever(vector_store: Chroma, k: int = K):
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": k})


def load_docs_and_get_retriever():
    vector_store = build_vector_store()
    retriever = get_retriever(vector_store=vector_store)

    return retriever