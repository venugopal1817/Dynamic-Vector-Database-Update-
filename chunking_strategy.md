# %%
import os
import hashlib
import json
from datetime import datetime
from tqdm import tqdm
from pypdf import PdfReader
from docx import Document

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

from langchain.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

# %%
BASE_DB_DIR = "chroma_db"
REGISTRY_PATH = "hash_registry.json"
BASE_FOLDER = "2024-congress"
INCREMENTAL_FOLDER = "2025-congress"

os.makedirs(BASE_DB_DIR, exist_ok=True)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# %%
vectordb = Chroma(
    collection_name="document_chunks",
    persist_directory=BASE_DB_DIR,
    embedding_function=embedding_model
)

# %%
def load_registry():
    if os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, "r") as f:
            return json.load(f)
    return {}

def save_registry(registry):
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)

def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

# %%
def read_file_content(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join([page.extract_text() or "" for page in reader.pages])

    elif ext in [".docx", ".doc"]:
        try:
            doc = Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception as e:
            print(f" Could not read {file_path}: {e}")
            return ""

    else:
        print(f"Skipping unsupported file type: {file_path}")
        return ""


# %%
def text_to_chunks(text, file_name):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(text)
    chunk_data = []
    for i, chunk in enumerate(chunks):
        chunk_id = f"{file_name}_chunk_{i}"
        chunk_data.append({
            "id": chunk_id,
            "text": chunk,
            "metadata": {"source": file_name, "chunk": i}
        })
    return chunk_data

# %%


# %%
def process_folder(folder_path, registry):
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if not os.path.isfile(file_path):
            continue

        f_hash = file_hash(file_path)
        if file in registry and registry[file]["file_hash"] == f_hash:
            print(f"Skipping unchanged file: {file}")
            continue

        print(f"📘 Processing file: {file}")

        text = read_file_content(file_path)
        chunks = text_to_chunks(text, file)

        # Embed and upsert
        vectordb.add_texts(
            texts=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            ids=[c["id"] for c in chunks]
        )

        # Update registry
        registry[file] = {
            "file_hash": f_hash,
            "chunks": [c["id"] for c in chunks]
        }

    return registry

# %% [markdown]
# ## # Step 1: Baseline 2024 Embedding
# 

# %%
registry = load_registry()
print(" Starting baseline embedding for 2024 folder...")
registry = process_folder(BASE_FOLDER, registry)
save_registry(registry)
vectordb.persist()
print(" Baseline 2024 embedding complete!")


# %%
print("Vector count:", vectordb._collection.count())

sample = vectordb._collection.peek(1500)
print(f"\ Sample documents stored:\n")
for i, meta in enumerate(sample["metadatas"]):
    print(f"{i+1}. {meta}")


# %%


# %% [markdown]
# ## Step 2: Detect & Update Changes (2025 Folder)

# %%

NEW_FOLDER = "2025-congress"
REGISTRY_FILE = "hash_registry.json"

def file_hash(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def read_file_content(file_path):
    ext = os.path.splitext(file_path)[1].lower()

    if ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join([page.extract_text() or "" for page in reader.pages])

    elif ext in [".docx", ".doc"]:
        try:
            doc = Document(file_path)
            return "\n".join([p.text for p in doc.paragraphs])
        except Exception as e:
            print(f" Could not read {file_path}: {e}")
            return ""
    else:
        print(f"Skipping unsupported file type: {file_path}")
        return ""

def text_to_chunks(text, source_file, chunk_size=1000, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    texts = splitter.split_text(text)
    chunks = []
    for i, t in enumerate(texts):
        chunks.append({
            "id": f"{source_file}_chunk_{i}",
            "text": t,
            "metadata": {"source": source_file, "chunk": i}
        })
    return chunks

# %%

def update_vector_db(folder_path, registry, vectordb):
    files = os.listdir(folder_path)
    print(f" Files in folder: {files}")

    for file in files:
        path = os.path.join(folder_path, file)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(file)[1].lower()  # <- includes the dot now
        if ext not in [".pdf", ".txt", ".docx", ".doc"]:
            print(f"Skipping unsupported extension: {file}")
            continue

        # Compute hash
        new_hash = file_hash(path)

        # Determine file status
        if file not in registry:
            status = "NEW"
        elif registry[file]["file_hash"] != new_hash:
            status = "CHANGED"
        else:
            print(f"Unchanged file, skipping: {file}")
            continue

        print(f"🔄 {status} file: {file}, hash: {new_hash}")

        # Read file content
        text = read_file_content(path)
        print(f"Extracted text length: {len(text)}")
        if not text.strip():
            print(f" No text found in {file}, skipping embedding.")
            continue

        # Chunk text
        chunks = text_to_chunks(text, file)
        print(f"Chunks created: {len(chunks)}")
        if not chunks:
            print(f" No chunks created for {file}, skipping embedding.")
            continue

        # Upsert vectors
        vectordb.add_texts(
            texts=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
            ids=[c["id"] for c in chunks]
        )
        print(f" Upserted {len(chunks)} chunks for {file}")

        # Update registry
        registry[file] = {
            "file_hash": new_hash,
            "chunks": [c["id"] for c in chunks]
        }

    # Persist DB & registry
    vectordb.persist()
    with open(REGISTRY_FILE, "w") as f:
        json.dump(registry, f, indent=4)
    print("VectorDB and registry updated for 2025 folder")

with open(REGISTRY_FILE, "r") as f:
    old_registry = json.load(f)

update_vector_db(NEW_FOLDER, old_registry, vectordb)


