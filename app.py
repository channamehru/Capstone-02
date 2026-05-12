import streamlit as st
import pandas as pd
import numpy as np
import os
import tempfile
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


st.set_page_config(
    page_title="Custom Knowledge Chatbot",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Custom Knowledge Chatbot")
st.write(
    """
    This chatbot answers questions using uploaded **Excel files** and **text files** only.
    It does not search the open internet. It retrieves relevant context from your own documents.
    """
)

st.markdown("---")


# ---------------- Session State ----------------
if "documents" not in st.session_state:
    st.session_state.documents = []

if "document_sources" not in st.session_state:
    st.session_state.document_sources = []

if "vectorizer" not in st.session_state:
    st.session_state.vectorizer = None

if "doc_vectors" not in st.session_state:
    st.session_state.doc_vectors = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ---------------- Helper Functions ----------------
def read_excel_file(file):
    """
    Reads Excel or CSV file and converts rows into text chunks.
    """
    chunks = []
    source_names = []

    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        df = df.fillna("")

        for idx, row in df.iterrows():
            row_text = []
            for col in df.columns:
                row_text.append(f"{col}: {row[col]}")
            chunk = " | ".join(row_text)
            chunks.append(chunk)
            source_names.append(f"{file.name} - row {idx + 1}")

    except Exception as e:
        st.error(f"Could not read {file.name}: {e}")

    return chunks, source_names


def read_text_file(file):
    """
    Reads txt/md file and splits it into smaller chunks.
    """
    chunks = []
    source_names = []

    try:
        content = file.read().decode("utf-8", errors="ignore")
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

        if len(paragraphs) == 0:
            paragraphs = [content]

        for i, para in enumerate(paragraphs):
            # Further split very long paragraphs
            words = para.split()
            if len(words) > 180:
                for j in range(0, len(words), 150):
                    chunk = " ".join(words[j:j+150])
                    chunks.append(chunk)
                    source_names.append(f"{file.name} - chunk {i + 1}.{j//150 + 1}")
            else:
                chunks.append(para)
                source_names.append(f"{file.name} - chunk {i + 1}")

    except Exception as e:
        st.error(f"Could not read {file.name}: {e}")

    return chunks, source_names


def build_vector_database(documents):
    """
    Creates a simple local vector database using TF-IDF embeddings.
    For a beginner-friendly capstone, TF-IDF works well and does not require paid APIs.
    """
    vectorizer = TfidfVectorizer(stop_words="english")
    doc_vectors = vectorizer.fit_transform(documents)
    return vectorizer, doc_vectors


def retrieve_relevant_context(query, top_k=3):
    """
    Retrieves top matching document chunks for the user query.
    """
    if st.session_state.vectorizer is None or st.session_state.doc_vectors is None:
        return [], []

    query_vector = st.session_state.vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, st.session_state.doc_vectors).flatten()

    top_indices = similarities.argsort()[::-1][:top_k]
    contexts = []
    sources = []

    for idx in top_indices:
        if similarities[idx] > 0:
            contexts.append(st.session_state.documents[idx])
            sources.append(st.session_state.document_sources[idx])

    return contexts, sources


def generate_answer(query, contexts, sources):
    """
    Generates an answer using retrieved context.
    This is a rule-based response generator for offline/local use.
    It can be replaced with an OpenAI or local LLM model.
    """
    if len(contexts) == 0:
        return (
            "I could not find relevant information in the uploaded files. "
            "Please upload related Excel/text files or ask a question based on the available data."
        )

    answer = "Based on the uploaded knowledge files, here is the most relevant information:\n\n"

    for i, context in enumerate(contexts):
        answer += f"Source {i+1}: {sources[i]}\n"
        answer += f"{context}\n\n"

    answer += (
        "Summary: The answer above is generated only from the uploaded internal documents. "
        "Please verify important business or customer decisions with the original file if needed."
    )

    return answer


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("📁 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Excel, CSV, TXT, or MD files",
        type=["xlsx", "xls", "csv", "txt", "md"],
        accept_multiple_files=True
    )

    build_button = st.button("Build Knowledge Base")

    st.markdown("---")
    st.header("💬 Chat History")

    if len(st.session_state.chat_history) == 0:
        st.write("No chat history yet.")
    else:
        for i, item in enumerate(st.session_state.chat_history[-10:]):
            st.write(f"**Q{i+1}:** {item['question'][:50]}...")
            st.caption(item["time"])


# ---------------- Main Tabs ----------------
tab1, tab2, tab3 = st.tabs([
    "💬 Chat Interface",
    "📤 File Upload",
    "📚 Knowledge Base"
])


with tab2:
    st.subheader("Upload Excel and Text Files")

    st.write(
        """
        Supported file types:
        - Excel: `.xlsx`, `.xls`
        - CSV: `.csv`
        - Text: `.txt`, `.md`
        """
    )

    if uploaded_files:
        st.write("### Uploaded Files")
        for f in uploaded_files:
            st.write(f"- {f.name}")

    if build_button:
        all_chunks = []
        all_sources = []

        for file in uploaded_files:
            if file.name.endswith((".xlsx", ".xls", ".csv")):
                chunks, sources = read_excel_file(file)
            elif file.name.endswith((".txt", ".md")):
                chunks, sources = read_text_file(file)
            else:
                chunks, sources = [], []

            all_chunks.extend(chunks)
            all_sources.extend(sources)

        if len(all_chunks) == 0:
            st.error("No readable text was found in the uploaded files.")
        else:
            st.session_state.documents = all_chunks
            st.session_state.document_sources = all_sources
            st.session_state.vectorizer, st.session_state.doc_vectors = build_vector_database(all_chunks)

            st.success(f"Knowledge base built successfully with {len(all_chunks)} text chunks.")

    st.info(
        """
        After uploading files, click **Build Knowledge Base**. 
        Then go to the Chat Interface tab and ask questions.
        """
    )


with tab1:
    st.subheader("Ask Questions from Your Uploaded Files")

    if len(st.session_state.documents) == 0:
        st.warning("Please upload files and build the knowledge base first.")
    else:
        st.success(f"Knowledge base ready with {len(st.session_state.documents)} chunks.")

    query = st.text_input("Enter your question:")

    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("Ask")
    with col2:
        top_k = st.slider("Number of context chunks", 1, 5, 3)

    if ask_button and query:
        contexts, sources = retrieve_relevant_context(query, top_k=top_k)
        answer = generate_answer(query, contexts, sources)

        st.session_state.chat_history.append({
            "question": query,
            "answer": answer,
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        st.markdown("### Assistant Answer")
        st.write(answer)

        if len(sources) > 0:
            st.markdown("### Retrieved Sources")
            for src in sources:
                st.write(f"- {src}")


with tab3:
    st.subheader("Knowledge Base Preview")

    if len(st.session_state.documents) == 0:
        st.write("No knowledge base has been created yet.")
    else:
        preview_df = pd.DataFrame({
            "Source": st.session_state.document_sources,
            "Text Chunk": st.session_state.documents
        })

        st.dataframe(preview_df.head(50), use_container_width=True)

        st.write("### Knowledge Base Statistics")
        col1, col2 = st.columns(2)
        col1.metric("Total Chunks", len(st.session_state.documents))
        col2.metric("Total Sources", len(set(st.session_state.document_sources)))


st.markdown("---")
st.write(
    """
    **Project Note:** This beginner-friendly version uses TF-IDF embeddings as a local vector database. 
    For production-level systems, you can replace it with OpenAI embeddings, Sentence Transformers, FAISS, or ChromaDB.
    """
)
