
import os
import uuid
import streamlit as st
import chromadb

from pathlib import Path
from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)


# ==========================================
# 2. INITIALIZE CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = chroma_client.get_or_create_collection(
    name="documind_documents",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 3. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.subheader("Your AI-powered document assistant")

st.write(
    "Upload a PDF, process its content, and prepare it for AI-powered search."
)


# ==========================================
# 4. PDF UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file:

    st.success("PDF uploaded successfully!")

    # ======================================
    # 5. PDF TEXT EXTRACTION
    # ======================================

    pdf_reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    document_text = ""

    for page_number, page in enumerate(
        pdf_reader.pages,
        start=1
    ):

        text = page.extract_text() or ""

        document_text += f"\n{text}"

    st.write("File name:", uploaded_file.name)

    st.write(
        "Total pages:",
        len(pdf_reader.pages)
    )

    st.write(
        "Extracted characters:",
        len(document_text)
    )

    if not document_text.strip():

        st.warning(
            "No readable text found. This PDF may require OCR."
        )

        st.stop()


    # ======================================
    # 6. TEXT CHUNKING
    # ======================================

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_text(
        document_text
    )

    st.divider()

    st.subheader("📦 Document Chunking")

    st.write("Total chunks created:", len(chunks))


    # Display individual chunks
    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        with st.expander(f"Chunk {index}"):

            st.write(chunk)


    # Display complete extracted text
    with st.expander("View complete extracted PDF text"):

        st.text(document_text)


    # ======================================
    # 7. GEMINI EMBEDDINGS + CHROMADB STORAGE
    # ======================================

    st.divider()

    st.subheader("🧠 Gemini Embeddings")

    if st.button("Generate Embeddings & Store"):

        try:

            all_embeddings = []

            progress = st.progress(0)

            status = st.empty()

            batch_size = 50

            total_batches = (
                len(chunks) + batch_size - 1
            ) // batch_size

            # Generate embeddings in batches
            for start in range(
                0,
                len(chunks),
                batch_size
            ):

                batch = chunks[
                    start:start + batch_size
                ]

                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT"
                    )
                )

                batch_embeddings = [
                    item.values
                    for item in response.embeddings
                ]

                all_embeddings.extend(
                    batch_embeddings
                )

                completed_batches = (
                    start // batch_size
                ) + 1

                progress.progress(
                    completed_batches / total_batches
                )

                status.write(
                    f"Processing batch {completed_batches}/{total_batches}"
                )


            # Check embedding count
            if len(all_embeddings) != len(chunks):

                raise ValueError(
                    "Embedding count does not match chunk count."
                )


            # ==================================
            # 8. STORE DATA IN CHROMADB
            # ==================================

            document_id = str(uuid.uuid4())

            ids = [
                f"{document_id}_{index}"
                for index in range(len(chunks))
            ]

            metadatas = [
                {
                    "document_id": document_id,
                    "filename": uploaded_file.name,
                    "chunk_number": index
                }
                for index in range(len(chunks))
            ]

            collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=all_embeddings,
                metadatas=metadatas
            )


            # ==================================
            # 9. SAVE SESSION INFORMATION
            # ==================================

            st.session_state["doc_embeddings"] = all_embeddings

            st.session_state["document_id"] = document_id

            st.session_state["document_chunks"] = chunks


            # ==================================
            # 10. DISPLAY RESULTS
            # ==================================

            st.success(
                "Embeddings generated and stored successfully!"
            )

            st.write(
                "Document ID:",
                document_id
            )

            st.write(
                "Total embeddings:",
                len(all_embeddings)
            )

            st.write(
                "Vector dimensions:",
                len(all_embeddings[0])
            )

            st.write(
                "Total chunks stored:",
                collection.count()
            )

            st.write("First embedding preview:")

            st.code(
                str(all_embeddings[0][:10])
            )

            status.success(
                "All chunks successfully saved in ChromaDB!"
            )


        except Exception as error:

            st.error(
                f"Processing failed: {error}"
            )


    # ======================================
    # 11. QUESTION INPUT
    # ======================================

    st.divider()

    st.subheader("💬 Ask Your Document")

    question = st.text_input(
        "Ask a question about your document",
        placeholder="Example: What is this document about?"
    )

    if st.button("Ask DocuMind AI"):

        if not question:

            st.warning(
                "Please enter a question."
            )

        else:

            st.info(
                "Question received! Semantic retrieval will be implemented next."
            )


else:

    st.info(
        "Please upload a PDF to get started."
    )


# ==========================================
# 12. DATABASE INFORMATION
# ==========================================

with st.sidebar:

    st.header("📊 Database Information")

    st.metric(
        "Total stored chunks",
        collection.count()
    )

    st.caption(
        "ChromaDB stores document text and its embeddings locally."
    )
