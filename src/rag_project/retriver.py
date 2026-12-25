import os
import glob
import time

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

load_dotenv()  # loads OPENAI_API_KEY and PINECONE_API_KEY from .env

DATA_DIR = "data"
INDEX_NAME = "rag-chatbot"
DIMENSION = 3072  # must match text-embedding-3-large

FETCH_K = 5  # candidates taken from EACH search (vector and keyword)
FINAL_K = 2   # chunks returned at the end


# 1. LOAD ---- read every .md file in the data folder
def load_docs():
    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.md"):
        docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


# 2. CHUNK ---- split into smaller overlapping pieces
def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=150,
    )
    return splitter.split_documents(docs)


# helper: load + chunk in one call (used by both Pinecone ingestion and BM25)
def get_chunks():
    docs = load_docs()
    if not docs:
        raise ValueError(f"No .md files found in '{DATA_DIR}/'")
    return chunk_docs(docs)


# 3. BUILD ---- create the Pinecone index if missing, embed once, store
def load_store():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

    if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)

    index = pc.Index(INDEX_NAME)

    # if the index is empty, ingest; otherwise just connect
    if index.describe_index_stats()["total_vector_count"] == 0:
        chunks = get_chunks()
        print(f"Loaded {len(chunks)} chunks. Embedding...")
        return PineconeVectorStore.from_documents(
            chunks, embeddings, index_name=INDEX_NAME
        )

    return PineconeVectorStore(index=index, embedding=embeddings)


# 4. BASELINE ---- plain similarity search
def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": FINAL_K})