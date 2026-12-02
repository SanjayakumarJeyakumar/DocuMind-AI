
import streamlit as st
import os

from pathlib import Path
from io import BytesIO
from dotenv import load_dotenv
from pypdf import PdfReader
from google import genai
from google.genai import types
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------
# 1. Load API key
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API key not found. Check your .env file.")
    st.stop()

client = genai.Client(api_key=api_key)


# --------------------------------
# 2. Page configuration
# --------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuMind AI")
st.subheader("Your AI-powered document assistant")

st.write("Upload a PDF and explore its contents.")


# --------------------------------
# 3. PDF upload
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF document",
    type=["pdf"]
)


if uploaded_file:

    st.success("PDF uploaded successfully!")

    # Read PDF
    pdf_reader = PdfReader(
        BytesIO(uploaded_file.getvalue())
    )

    # Extract text
    document_text = ""

    for page_number, page in enumerate(
        pdf_reader.pages, start=1
    ):
        text = page.extract_text() or ""
        document_text += f"\n{text}"

    st.write("File name:", uploaded_file.name)
    st.write("Total pages:", len(pdf_reader.pages))
    st.write("Extracted characters:", len(document_text))


    # --------------------------------
    # 4. Text chunking
    # --------------------------------

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_text(document_text)

    st.divider()
    st.subheader("📦 Document Chunking")

    st.write("Total chunks created:", len(chunks))


    # --------------------------------
    # 5. Display chunks
    # --------------------------------

    for index, chunk in enumerate(chunks, start=1):
        with st.expander(f"Chunk {index}"):
            st.write(chunk)


    # --------------------------------
    # 6. Generate embeddings
    # --------------------------------

    st.divider()
    st.subheader("🧠 Gemini Embeddings")

    if st.button("Generate Embeddings"):

        if not chunks:
            st.warning("No text found in this PDF.")
        else:
            try:
                all_embeddings = []

                progress = st.progress(0)

                # Process chunks in batches
                batch_size = 50

                total_batches = (
                    len(chunks) + batch_size - 1
                ) // batch_size

                for start in range(0, len(chunks), batch_size):

                    batch = chunks[start:start + batch_size]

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

                    all_embeddings.extend(batch_embeddings)

                    completed_batches = (
                        start // batch_size
                    ) + 1

                    progress.progress(
                        completed_batches / total_batches
                    )

                # Save embeddings in session
                st.session_state["doc_embeddings"] = all_embeddings

                st.success("Embeddings generated successfully!")

                st.write(
                    "Total embeddings:",
                    len(all_embeddings)
                )

                st.write(
                    "Vector dimensions:",
                    len(all_embeddings[0])
                )

                st.write("First embedding preview:")

                st.code(
                    str(all_embeddings[0][:10])
                )

            except Exception as error:
                st.error(f"Embedding generation failed: {error}")


    # --------------------------------
    # 7. Question input
    # --------------------------------

    question = st.text_input(
        "Ask a question about your document",
        placeholder="Example: What is this document about?"
    )

    if st.button("Ask DocuMind AI"):

        if not question:
            st.warning("Please enter a question.")

        else:
            st.info(
                "Question received! Retrieval will be implemented next."
            )


else:
    st.info("Please upload a PDF to get started.")
