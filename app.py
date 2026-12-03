
import os
import uuid
import hashlib
import streamlit as st
import chromadb

from pathlib import Path
from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)


# ==========================================
# 2. CUSTOM UI STYLING
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #F8FAFC;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1rem;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

[data-testid="stFileUploader"] {
    background-color: white;
    border: 1px dashed #93C5FD;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stTextInput"] input {
    border-radius: 10px;
    border: 1px solid #CBD5E1;
}

[data-testid="stExpander"] {
    background-color: white;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. PURE PYTHON TEXT CHUNKING
# ==========================================

def split_text(text, chunk_size=500, overlap=100):

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        # Try to end at a natural text boundary
        if end < text_length:

            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - overlap, start + 1)

    return chunks


# ==========================================
# 4. INITIALIZE GEMINI
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"

GENERATION_MODEL = "gemini-3.5-flash-lite"


# ==========================================
# 5. INITIALIZE CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path=str(BASE_DIR / "chroma_db")
)

collection = chroma_client.get_or_create_collection(
    name="documind_documents",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# 6. SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 📚 DocuMind AI")

    st.caption("Intelligent Document Workspace")

    st.divider()

    st.markdown("### 📊 Database Overview")

    st.metric("Stored Chunks", collection.count())

    st.divider()

    st.caption("Powered by Gemini and ChromaDB")


# ==========================================
# 7. APPLICATION HEADER
# ==========================================

header_icon, header_text = st.columns(
    [0.12, 0.88],
    vertical_alignment="center"
)

with header_icon:
    st.markdown("# 📚")

with header_text:
    st.title("DocuMind AI")
    st.caption("Intelligent document understanding powered by AI")


# ==========================================
# 8. WELCOME SECTION
# ==========================================

st.divider()

st.markdown("## Your document workspace 👋")

st.markdown(
    "Upload your documents, explore their contents, "
    "and get intelligent answers using AI."
)


# ==========================================
# 9. DOCUMENT UPLOAD
# ==========================================

st.markdown("### 📤 Upload your document")

with st.container(border=True):

    st.caption("Select a PDF document to begin.")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed"
    )

    st.caption("Supported format: PDF")


# ==========================================
# 10. PDF EXTRACTION
# ==========================================

if uploaded_file:

    file_bytes = uploaded_file.getvalue()

    current_file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    st.divider()

    st.markdown("### 📄 Document Information")

    try:

        pdf_reader = PdfReader(BytesIO(file_bytes))

        document_text = ""

        for page in pdf_reader.pages:

            document_text += "\n" + (page.extract_text() or "")

    except Exception as error:

        st.error(f"Could not read PDF: {error}")
        st.stop()

    if not document_text.strip():

        st.warning("No readable text found. This PDF may require OCR.")
        st.stop()


    # ======================================
    # 11. DOCUMENT STATISTICS
    # ======================================

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Total Pages", len(pdf_reader.pages))

    metric2.metric(
        "Extracted Characters",
        f"{len(document_text):,}"
    )

    metric3.metric(
        "File Size",
        f"{len(file_bytes) / 1024:.1f} KB"
    )

    st.caption(f"Uploaded file: {uploaded_file.name}")


    # ======================================
    # 12. TEXT CHUNKING
    # ======================================

    chunks = split_text(
        document_text,
        chunk_size=500,
        overlap=100
    )

    st.divider()

    st.markdown("### 📦 Document Processing")

    st.write(f"Total chunks created: **{len(chunks)}**")

    with st.expander("View document chunks"):

        for index, chunk in enumerate(chunks, start=1):

            st.markdown(f"**Chunk {index}**")
            st.write(chunk)
            st.divider()

    with st.expander("View complete extracted text"):

        st.text(document_text)


    # ======================================
    # 13. GENERATE EMBEDDINGS AND STORE
    # ======================================

    st.divider()

    st.markdown("### 🧠 AI Processing")

    if st.button("Generate Embeddings & Store", use_container_width=True):

        try:

            all_embeddings = []

            progress = st.progress(0)

            status = st.empty()

            batch_size = 50

            total_batches = (
                len(chunks) + batch_size - 1
            ) // batch_size

            for start in range(0, len(chunks), batch_size):

                batch = chunks[start:start + batch_size]

                response = client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type="RETRIEVAL_DOCUMENT"
                    )
                )

                batch_embeddings = [
                    item.values for item in response.embeddings
                ]

                all_embeddings.extend(batch_embeddings)

                completed = start // batch_size + 1

                progress.progress(completed / total_batches)

                status.write(
                    f"Processing batch {completed}/{total_batches}"
                )

            if len(all_embeddings) != len(chunks):
                raise ValueError("Embedding count mismatch.")

            document_id = str(uuid.uuid4())

            ids = [
                f"{document_id}_{i}"
                for i in range(len(chunks))
            ]

            metadatas = [
                {
                    "document_id": document_id,
                    "filename": uploaded_file.name,
                    "chunk_number": i
                }
                for i in range(len(chunks))
            ]

            collection.upsert(
                ids=ids,
                documents=chunks,
                embeddings=all_embeddings,
                metadatas=metadatas
            )

            st.session_state["document_id"] = document_id
            st.session_state["document_hash"] = current_file_hash
            st.session_state["document_chunks"] = len(chunks)

            st.success("Embeddings generated and stored successfully!")

            result1, result2, result3 = st.columns(3)

            result1.metric("Embeddings", len(all_embeddings))

            result2.metric(
                "Vector Dimensions",
                len(all_embeddings[0])
            )

            result3.metric("Stored Chunks", collection.count())

            with st.expander("Preview first embedding"):
                st.code(str(all_embeddings[0][:10]))

            st.rerun()

        except Exception as error:

            st.error(f"Processing failed: {error}")


    # ======================================
    # 14. RAG QUESTION ANSWERING
    # ======================================

    st.divider()

    st.markdown("### 💬 Ask Your Document")

    question = st.text_input(
        "Enter your question",
        placeholder="Example: What is this document about?",
        key="rag_question"
    )

    top_k = st.slider(
        "Number of relevant chunks",
        min_value=1,
        max_value=5,
        value=3
    )

    is_processed = (
        st.session_state.get("document_hash") == current_file_hash
        and "document_id" in st.session_state
    )

    if not is_processed:

        st.info("Generate and store embeddings before asking questions.")

    if st.button(
        "✨ Generate AI Answer",
        use_container_width=True,
        disabled=not is_processed
    ):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                # Embed the question
                with st.spinner("Understanding your question..."):

                    query_response = client.models.embed_content(
                        model=EMBEDDING_MODEL,
                        contents=question,
                        config=types.EmbedContentConfig(
                            task_type="RETRIEVAL_QUERY"
                        )
                    )

                    query_embedding = query_response.embeddings[0].values


                # Retrieve relevant chunks
                with st.spinner("Searching your document..."):

                    results = collection.query(
                        query_embeddings=[query_embedding],
                        n_results=min(
                            top_k,
                            st.session_state["document_chunks"]
                        ),
                        where={
                            "document_id": st.session_state["document_id"]
                        },
                        include=[
                            "documents",
                            "distances",
                            "metadatas"
                        ]
                    )

                retrieved_documents = results["documents"][0]
                retrieved_distances = results["distances"][0]
                retrieved_metadatas = results["metadatas"][0]

                if not retrieved_documents:
                    st.warning("No relevant information found.")
                    st.stop()


                # Build document context
                context_parts = []

                for index, (document, metadata) in enumerate(
                    zip(retrieved_documents, retrieved_metadatas),
                    start=1
                ):

                    context_parts.append(
                        f"""
                        SOURCE {index}
                        File: {metadata['filename']}
                        Chunk: {metadata['chunk_number'] + 1}

                        Content:
                        {document}
                        """
                    )

                retrieved_context = "\n\n".join(context_parts)


                # Generate answer with Gemini
                system_instruction = """
                You are DocuMind AI, a document question-answering assistant.

                Answer the user's question using ONLY the supplied
                document context.

                Rules:
                1. Do not invent facts.
                2. If the answer is not available, clearly say so.
                3. Give clear and easy-to-understand answers.
                4. Use bullet points when useful.
                5. Mention relevant source numbers when possible.
                """

                prompt = f"""
                DOCUMENT CONTEXT:

                {retrieved_context}

                USER QUESTION:

                {question}

                Answer using the supplied document context.
                """

                with st.spinner("Gemini is generating your answer..."):

                    answer_response = client.models.generate_content(
                        model=GENERATION_MODEL,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.2
                        )
                    )

                    answer = answer_response.text


                if not answer:

                    st.warning("Gemini returned an empty response.")
                    st.stop()


                # Display answer
                st.divider()

                st.markdown("### 🤖 DocuMind AI Answer")

                with st.container(border=True):
                    st.markdown(answer)


                # Display sources
                st.markdown("### 📚 Retrieved Sources")

                for index, (document, distance, metadata) in enumerate(
                    zip(
                        retrieved_documents,
                        retrieved_distances,
                        retrieved_metadatas
                    ),
                    start=1
                ):

                    with st.expander(
                        f"Source {index} · Distance: {distance:.4f}"
                    ):

                        st.write(document)

                        st.caption(
                            f"File: {metadata['filename']} | "
                            f"Chunk: {metadata['chunk_number'] + 1}"
                        )

            except Exception as error:

                st.error(f"RAG processing failed: {error}")


else:

    st.info("👆 Upload a PDF to begin your document analysis.")


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.caption(
    "DocuMind AI · Intelligent Document Assistant · Powered by Gemini and ChromaDB"
)
