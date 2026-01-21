from sentence_transformers import SentenceTransformer
import streamlit as st
from llama_cpp import Llama
import os
import PyPDF2
import faiss
import numpy as np
import json

# ---------- Page setup ----------
st.set_page_config(page_title="Offline AI Doc Q&A", layout="centered")
st.title("📄 Offline Document Q&A (USB)")

# ---------- Paths ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(BASE_DIR, "..", "models", "llm", "mistral-7b-instruct-q4.gguf"))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "data"))
os.makedirs(DATA_DIR, exist_ok=True)

# ---------- Load LLM ----------
@st.cache_resource
def load_model():
    return Llama(model_path=MODEL_PATH, n_ctx=1024, n_threads=4)

llm = load_model()

# ---------- Load offline embedding model ----------
@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")  # small, RAM-friendly (~384-dim)

embed_model = load_embed_model()

# ---------- Chat + Q&A memory ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- Embeddings store ----------
EMBED_FILE = os.path.join(DATA_DIR, "embeddings.json")
index = None
chunks = []

# ---------- Load existing embeddings ----------
if os.path.exists(EMBED_FILE):
    with open(EMBED_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
        chunks = data.get("chunks", [])
        if chunks:
            # Only keep vectors of correct shape
            valid_vectors = [np.array(c["vector"], dtype="float32") for c in chunks if isinstance(c["vector"], list) and len(c["vector"]) == 384]
            if valid_vectors:
                vectors = np.array(valid_vectors, dtype="float32")
                index = faiss.IndexFlatL2(vectors.shape[1])
                index.add(vectors)

# ---------- Functions ----------

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=250, overlap=50):  # overlapping chunks for context
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

def add_document(file, file_name):
    global index, chunks

    # Extract text
    if file.name.endswith(".pdf"):
        text = extract_text_from_pdf(file)
    else:
        text = file.read().decode("utf-8")

    # Chunk text with overlap
    new_chunks = chunk_text(text, chunk_size=250, overlap=50)

    # Generate embeddings and filter invalid chunks
    for c in new_chunks:
        if not c.strip():  # skip empty
            continue
        vec = embed_model.encode(c).astype("float32")
        if vec.ndim != 1 or vec.shape[0] != 384:
            st.warning(f"Skipped a chunk with invalid embedding size: {vec.shape}")
            continue
        chunks.append({"text": c, "vector": vec.tolist(), "file": file_name})

    # Rebuild FAISS index if there is at least one valid chunk
    if chunks:
        valid_chunks = [c for c in chunks if isinstance(c["vector"], list) and len(c["vector"]) == 384]
        vectors = np.array([np.array(c["vector"], dtype="float32") for c in valid_chunks], dtype="float32")
        index = faiss.IndexFlatL2(vectors.shape[1])
        index.add(vectors)

        # Save valid chunks to disk
        with open(EMBED_FILE, "w", encoding="utf-8") as f:
            json.dump({"chunks": valid_chunks}, f)

def query_document(question, top_k=3):  # top_k=3 for better coverage
    if index is None or len(chunks) == 0:
        return "No documents loaded yet."

    q_vec = embed_model.encode(question).astype("float32").reshape(1, -1)
    if q_vec.shape[1] != 384:
        return "Question embedding size mismatch!"

    D, I = index.search(q_vec, top_k)
    retrieved = [chunks[i]["text"] for i in I[0]]
    context = "\n".join(retrieved)

    prompt = f"Use the following context to answer the question.\nContext:\n{context}\nQuestion: {question}\nAnswer:"
    result = llm(prompt, max_tokens=256, temperature=0.7, repeat_penalty=1.1, stop=["Question:"])
    return result["choices"][0]["text"].strip()

# ---------- UI ----------

uploaded_file = st.file_uploader("Upload PDF / TXT document", type=["pdf", "txt"])
if uploaded_file:
    add_document(uploaded_file, uploaded_file.name)
    st.success(f"Document '{uploaded_file.name}' added successfully!")

question = st.text_input("Ask a question about your documents:")
if question:
    answer = query_document(question, top_k=3)  # retrieve 3 chunks
    st.text_area("Answer:", value=answer, height=150)
