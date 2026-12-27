
"""
ARHA - RAG Engine
-----------------
Features:
1. Multiple PDF extraction using PyMuPDF
2. Page-level metadata preservation
3. Intelligent text chunking
4. Google Gemini API embeddings
5. FAISS vector indexing
6. Similarity-based retrieval
7. Source and page citations
8. PDF page rendering with text highlighting

IMPORTANT:
- Embeddings are generated through Google's API.
- No local HuggingFace or PyTorch embedding model.
- Similarity percentages are retrieval scores,
  NOT calibrated probabilities.
"""

import os
import hashlib
from io import BytesIO
from typing import Sequence, Optional, Any

import pymupdf as fitz
import json

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

from langchain_google_genai import GoogleGenerativeAIEmbeddings


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

EMBEDDING_MODEL = "models/gemini-embedding-001"

DEFAULT_CHUNK_SIZE = 1000

DEFAULT_CHUNK_OVERLAP = 180

DEFAULT_TOP_K = 4

DEFAULT_MIN_SIMILARITY = 0.35

MAX_PDF_SIZE_MB = 25


# --------------------------------------------------
# API KEY RESOLUTION
# --------------------------------------------------

def resolve_google_api_key(
    api_key: Optional[str] = None
) -> str:
    """
    Resolve Google API key.

    Priority:
    1. Explicit function argument
    2. Environment variable
    3. Streamlit secrets

    Streamlit is imported lazily to keep this
    module usable outside the Streamlit frontend.
    """

    if api_key and api_key.strip():
        return api_key.strip()

    key = (
        os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )

    if key:
        return key.strip()

    try:
        import streamlit as st

        key = (
            st.secrets.get("GOOGLE_API_KEY")
            or st.secrets.get("GEMINI_API_KEY")
        )

        if key:
            return str(key).strip()

    except Exception:
        pass

    raise ValueError(
        "Google API key missing. "
        "Add GOOGLE_API_KEY to your environment "
        "or Streamlit secrets."
    )


# --------------------------------------------------
# EMBEDDING INITIALIZATION
# --------------------------------------------------

def get_embeddings(
    api_key: Optional[str] = None
) -> GoogleGenerativeAIEmbeddings:
    """
    Initialize Google's API-based embedding model.

    No local ML model is downloaded.
    """

    google_key = resolve_google_api_key(api_key)

    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=google_key
    )


# --------------------------------------------------
# PDF VALIDATION
# --------------------------------------------------

def validate_pdf(
    filename: str,
    pdf_bytes: bytes
) -> None:
    """Validate PDF input before processing."""

    if not isinstance(pdf_bytes, bytes):
        raise TypeError(
            f"{filename}: PDF content must be bytes."
        )

    if not pdf_bytes:
        raise ValueError(
            f"{filename}: PDF file is empty."
        )

    max_size = MAX_PDF_SIZE_MB * 1024 * 1024

    if len(pdf_bytes) > max_size:
        raise ValueError(
            f"{filename}: PDF exceeds "
            f"{MAX_PDF_SIZE_MB} MB limit."
        )

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError(
            f"{filename}: Invalid PDF file."
        )


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def extract_pdf_documents(
    pdf_files: Sequence[tuple[str, bytes]]
) -> tuple[list[Document], dict]:
    """
    Extract text page-by-page from multiple PDFs.

    Input:
        [
            ("notes.pdf", pdf_bytes),
            ("book.pdf", pdf_bytes)
        ]

    Output:
        Documents with metadata:
        - source
        - page
        - total_pages
        - file_hash
    """

    if not pdf_files:
        raise ValueError(
            "Please upload at least one PDF."
        )

    documents = []

    stats = {
        "total_files": len(pdf_files),
        "total_pages": 0,
        "processed_pages": 0,
        "empty_pages": 0,
        "errors": []
    }

    for filename, pdf_bytes in pdf_files:

        filename = os.path.basename(str(filename))

        try:

            validate_pdf(filename, pdf_bytes)

            file_hash = hashlib.sha256(
                pdf_bytes
            ).hexdigest()

            pdf_document = fitz.open(
                stream=pdf_bytes,
                filetype="pdf"
            )

            try:

                if pdf_document.is_encrypted:
                    if not pdf_document.authenticate(""):
                        raise ValueError(
                            "Password-protected PDFs "
                            "are not supported."
                        )

                page_count = len(pdf_document)

                if page_count == 0:
                    raise ValueError(
                        "PDF contains no pages."
                    )

                stats["total_pages"] += page_count

                for page_index in range(page_count):

                    page = pdf_document.load_page(
                        page_index
                    )

                    text = page.get_text("text").strip()

                    if not text:
                        stats["empty_pages"] += 1
                        continue

                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": filename,
                                "page": page_index + 1,
                                "total_pages": page_count,
                                "file_hash": file_hash
                            }
                        )
                    )

                    stats["processed_pages"] += 1

            finally:
                pdf_document.close()

        except Exception as exc:

            stats["errors"].append({
                "file": filename,
                "error": str(exc)
            })

    if not documents:
        raise ValueError(
            "No extractable text found in uploaded PDFs. "
            "The PDFs may be scanned images. "
            "Scanned-document OCR will be added "
            "through the vision module."
        )

    return documents, stats


# --------------------------------------------------
# TEXT CHUNKING
# --------------------------------------------------

def split_documents(
    documents: Sequence[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[Document]:
    """
    Split PDF documents into overlapping chunks.

    Original metadata is preserved.
    """

    if not documents:
        raise ValueError(
            "No documents available for chunking."
        )

    if chunk_size < 100:
        raise ValueError(
            "Chunk size must be at least 100."
        )

    if chunk_overlap < 0:
        raise ValueError(
            "Chunk overlap cannot be negative."
        )

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller "
            "than chunk size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],
        add_start_index=True
    )

    chunks = splitter.split_documents(
        list(documents)
    )

    if not chunks:
        raise ValueError(
            "Text chunking produced no results."
        )

    return chunks


# --------------------------------------------------
# BUILD FAISS VECTOR DATABASE
# --------------------------------------------------

def build_vector_store(
    pdf_files: Sequence[tuple[str, bytes]],
    api_key: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> tuple[FAISS, dict]:
    """
    Build a FAISS index from multiple PDFs.

    Uses normalized vectors so that squared
    Euclidean distance can be converted into
    cosine similarity.

    Returns:
        vector_store, indexing_stats
    """

    # Step 1: Extract PDF text
    documents, extraction_stats = (
        extract_pdf_documents(pdf_files)
    )

    # Step 2: Split text into chunks
    chunks = split_documents(
        documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Step 3: Initialize API embeddings
    embeddings = get_embeddings(api_key)

    # Step 4: Build normalized FAISS index
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
        normalize_L2=True,
        distance_strategy=(
            DistanceStrategy.EUCLIDEAN_DISTANCE
        )
    )

    stats = {
        **extraction_stats,
        "total_chunks": len(chunks),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": EMBEDDING_MODEL,
        "index_status": "ready"
    }

    return vector_store, stats


# --------------------------------------------------
# COSINE SIMILARITY CONVERSION
# --------------------------------------------------

def l2_distance_to_cosine(
    squared_l2_distance: float
) -> float:
    """
    Convert squared Euclidean distance into
    cosine similarity for normalized vectors.

    Formula:
        cosine = 1 - (squared_L2_distance / 2)

    Output range:
        -1.0 to 1.0
    """

    distance = max(
        0.0,
        float(squared_l2_distance)
    )

    cosine = 1.0 - (distance / 2.0)

    return max(-1.0, min(1.0, cosine))


def similarity_percentage(
    cosine_similarity: float
) -> float:
    """
    Convert cosine similarity into a display score.

    This is a similarity indicator, not
    a probability that the answer is correct.
    """

    return round(
        max(0.0, min(1.0, cosine_similarity))
        * 100,
        2
    )


# --------------------------------------------------
# RETRIEVE RELEVANT PDF CHUNKS
# --------------------------------------------------

def retrieve_relevant_chunks(
    vector_store: FAISS,
    question: str,
    k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY
) -> dict:
    """
    Search the FAISS database.

    Returns relevant chunks, citations,
    similarity scores and formatted context.

    If nothing passes the threshold,
    found = False.
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError(
            "min_similarity must be between 0 and 1."
        )

    k = max(1, min(int(k), 20))

    search_results = (
        vector_store.similarity_search_with_score(
            question,
            k=k
        )
    )

    matches = []

    for document, distance in search_results:

        cosine = l2_distance_to_cosine(
            distance
        )

        score = similarity_percentage(cosine)

        matches.append({
            "content": document.page_content,
            "source": document.metadata.get(
                "source", "Unknown"
            ),
            "page": document.metadata.get(
                "page", 1
            ),
            "total_pages": document.metadata.get(
                "total_pages"
            ),
            "file_hash": document.metadata.get(
                "file_hash"
            ),
            "start_index": document.metadata.get(
                "start_index"
            ),
            "cosine_similarity": round(cosine, 4),
            "similarity_percentage": score,
            "distance": float(distance)
        })

    # Highest similarity first
    matches.sort(
        key=lambda item: item["cosine_similarity"],
        reverse=True
    )

    relevant_matches = [
        match
        for match in matches
        if match["cosine_similarity"] >= min_similarity
    ]

    context_parts = []

    for index, match in enumerate(
        relevant_matches,
        start=1
    ):

        context_parts.append(
            f"""
[SOURCE {index}]
File: {match['source']}
Page: {match['page']}
Similarity: {match['similarity_percentage']}%

Content:
{match['content']}
""".strip()
        )

    context = "\n\n".join(context_parts)

    best_similarity = (
        relevant_matches[0]["similarity_percentage"]
        if relevant_matches
        else 0.0
    )

    return {
        "found": bool(relevant_matches),
        "question": question,
        "matches": relevant_matches,
        "all_matches": matches,
        "context": context,
        "best_similarity": best_similarity,
        "total_matches": len(relevant_matches),
        "message": (
            "Relevant PDF context found."
            if relevant_matches
            else "No sufficiently relevant PDF context found."
        )
    }


# --------------------------------------------------
# FORMAT CITATIONS
# --------------------------------------------------

def format_citations(
    matches: Sequence[dict]
) -> list[dict]:
    """Create clean, unique PDF source citations."""

    citations = []

    seen = set()

    for match in matches:

        source = match.get(
            "source", "Unknown"
        )

        page = match.get("page", 1)

        key = (source, page)

        if key in seen:
            continue

        seen.add(key)

        citations.append({
            "source": source,
            "page": page,
            "similarity": match.get(
                "similarity_percentage", 0
            ),
            "label": f"{source} · Page {page}"
        })

    return citations


# --------------------------------------------------
# RENDER PDF PAGE WITH HIGHLIGHT
# --------------------------------------------------

def render_pdf_page(
    pdf_bytes: bytes,
    page_number: int,
    highlight_text: Optional[str] = None,
    zoom: float = 1.5
) -> bytes:
    """
    Render a PDF page as PNG.

    page_number is one-based.

    If highlight_text is supplied,
    matching text is highlighted in yellow.

    Returns:
        PNG image bytes.
    """

    validate_pdf(
        "highlight.pdf",
        pdf_bytes
    )

    if page_number < 1:
        raise ValueError(
            "Page number must start from 1."
        )

    if not 0.5 <= zoom <= 3.0:
        raise ValueError(
            "Zoom must be between 0.5 and 3.0."
        )

    pdf_document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    try:

        if page_number > len(pdf_document):
            raise ValueError(
                f"Page {page_number} does not exist."
            )

        page = pdf_document.load_page(
            page_number - 1
        )

        if highlight_text:

            # Search a manageable exact text excerpt.
            needle = highlight_text.strip()[:180]

            if needle:

                rectangles = page.search_for(
                    needle,
                    quads=True
                )

                # Highlight every exact match found.
                for rectangle in rectangles:
                    annotation = (
                        page.add_highlight_annot(
                            rectangle
                        )
                    )

                    annotation.update()

        matrix = fitz.Matrix(
            zoom,
            zoom
        )

        pixmap = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        return pixmap.tobytes(
            "png"
        )

    finally:
        pdf_document.close()


# --------------------------------------------------
# DOCUMENT FINGERPRINT
# --------------------------------------------------

def calculate_document_fingerprint(
    pdf_files: Sequence[tuple[str, bytes]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> str:
    """
    Generate a stable hash for an uploaded
    collection of PDFs and chunking settings.

    Useful for preventing unnecessary re-indexing.
    """

    hasher = hashlib.sha256()

    for filename, pdf_bytes in sorted(
        pdf_files,
        key=lambda item: item[0].lower()
    ):

        hasher.update(
            os.path.basename(filename).encode(
                "utf-8"
            )
        )

        hasher.update(
            hashlib.sha256(pdf_bytes).digest()
        )

    hasher.update(
        str(chunk_size).encode()
    )

    hasher.update(
        str(chunk_overlap).encode()
    )

    hasher.update(
        EMBEDDING_MODEL.encode()
    )

    return hasher.hexdigest()


# --------------------------------------------------
# ENGINE HEALTH CHECK
# --------------------------------------------------

def rag_health_check() -> dict:
    """Check local RAG dependencies."""

    try:

        import faiss

        return {
            "status": "ready",
            "pymupdf": fitz.VersionBind,
            "faiss": faiss.__version__,
            "embedding_model": EMBEDDING_MODEL
        }

    except ImportError as exc:

        return {
            "status": "error",
            "message": str(exc)
        }
# --------------------------------------------------
# PERSISTENT PDF WORKSPACE INTEGRATION
# --------------------------------------------------

def _get_pdf_workspace_paths(
    user_id: int,
    workspace_id: int
) -> tuple[str, str]:
    """Return persistent FAISS index and manifest paths."""

    base_dir = os.getenv(
        "ARHA_DATA_DIR",
        os.path.join(os.path.dirname(__file__), "data")
    )

    workspace_dir = os.path.join(
        base_dir,
        "pdf_indexes",
        f"user_{int(user_id)}",
        f"workspace_{int(workspace_id)}"
    )

    index_dir = os.path.join(workspace_dir, "faiss_index")
    manifest_path = os.path.join(
        workspace_dir,
        "manifest.json"
    )

    return index_dir, manifest_path


def _get_owned_workspace(
    user_id: int,
    workspace_id: int
) -> dict:
    """Verify that the workspace belongs to the teacher."""

    import db_manager

    workspace = db_manager.get_pdf_workspace(
        user_id,
        workspace_id
    )

    if not workspace:
        raise ValueError(
            "PDF workspace not found or access denied."
        )

    return workspace


def _read_workspace_manifest(
    manifest_path: str
) -> dict | None:
    """Read the saved index manifest safely."""

    if not os.path.isfile(manifest_path):
        return None

    try:
        with open(
            manifest_path,
            "r",
            encoding="utf-8"
        ) as file:
            manifest = json.load(file)

        return manifest if isinstance(manifest, dict) else None

    except (OSError, json.JSONDecodeError):
        return None


def index_pdf_workspace(
    user_id: int,
    workspace_id: int,
    pdf_files: Sequence[tuple[str, bytes]],
    api_key: Optional[str] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> dict:
    """
    Save PDFs in the database and build a persistent FAISS index.

    Existing indexed documents in the workspace are retained.
    Newly uploaded documents are added to the same workspace.

    Returns:
        workspace_id, document records, fingerprint and stats.
    """

    import db_manager

    _get_owned_workspace(user_id, workspace_id)

    if not pdf_files:
        raise ValueError("Please provide at least one PDF.")

    # Validate all uploads before saving anything.
    normalized_files = []

    for filename, file_bytes in pdf_files:
        filename = os.path.basename(str(filename))

        validate_pdf(filename, file_bytes)

        if not filename.lower().endswith(".pdf"):
            raise ValueError(
                f"{filename}: Only PDF files are supported."
            )

        normalized_files.append((filename, file_bytes))

    index_dir, manifest_path = _get_pdf_workspace_paths(
        user_id,
        workspace_id
    )

    workspace_dir = os.path.dirname(index_dir)
    os.makedirs(workspace_dir, exist_ok=True)

    # Retain documents from the previous workspace index.
    previous_manifest = _read_workspace_manifest(
        manifest_path
    )

    document_ids = []

    if previous_manifest:
        for document_id in previous_manifest.get(
            "document_ids", []
        ):
            try:
                document_id = int(document_id)

                existing = db_manager.get_pdf_document(
                    user_id,
                    workspace_id,
                    document_id
                )

                if existing:
                    document_ids.append(document_id)

            except (TypeError, ValueError):
                continue

    # Save newly uploaded PDFs in permanent database storage.
    for filename, file_bytes in normalized_files:

        try:
            pdf = fitz.open(
                stream=file_bytes,
                filetype="pdf"
            )

            try:
                page_count = len(pdf)

                if page_count < 1:
                    raise ValueError(
                        f"{filename}: PDF contains no pages."
                    )

            finally:
                pdf.close()

        except Exception as exc:
            raise ValueError(
                f"Could not read {filename}: {exc}"
            ) from exc

        saved = db_manager.save_pdf_document(
            user_id=user_id,
            workspace_id=workspace_id,
            original_name=filename,
            file_bytes=file_bytes,
            page_count=page_count
        )

        if not saved or not saved.get("success"):
            raise RuntimeError(
                f"Could not save PDF: {filename}"
            )

        document = saved.get("document")

        if not document or not document.get("id"):
            raise RuntimeError(
                f"Database did not return a document ID for {filename}."
            )

        document_id = int(document["id"])

        if document_id not in document_ids:
            document_ids.append(document_id)

    # Load the authoritative stored copies from database storage.
    stored_files = []
    document_records = []

    for document_id in document_ids:

        record = db_manager.get_pdf_document(
            user_id,
            workspace_id,
            document_id
        )

        if not record:
            continue

        file_path = db_manager.get_pdf_file_path(
            user_id,
            workspace_id,
            document_id
        )

        if not file_path or not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Stored PDF is missing: {record.get('original_name')}"
            )

        with open(file_path, "rb") as file:
            stored_bytes = file.read()

        validate_pdf(
            record["original_name"],
            stored_bytes
        )

        stored_files.append((
            record["original_name"],
            stored_bytes
        ))

        document_records.append(record)

    if not stored_files:
        raise ValueError(
            "No valid PDF documents found in this workspace."
        )

    # Calculate fingerprint for the complete workspace.
    fingerprint = calculate_document_fingerprint(
        stored_files,
        chunk_size,
        chunk_overlap
    )

    # Build the vector index.
    vector_store, stats = build_vector_store(
        pdf_files=stored_files,
        api_key=api_key,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    # Persist FAISS locally.
    os.makedirs(index_dir, exist_ok=True)

    vector_store.save_local(index_dir)

    # Save manifest only after successful index creation.
    manifest = {
        "user_id": int(user_id),
        "workspace_id": int(workspace_id),
        "document_ids": document_ids,
        "fingerprint": fingerprint,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "embedding_model": EMBEDDING_MODEL,
        "stats": stats
    }

    temporary_manifest = manifest_path + ".tmp"

    with open(
        temporary_manifest,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2
        )

    os.replace(
        temporary_manifest,
        manifest_path
    )

    return {
        "success": True,
        "workspace_id": workspace_id,
        "documents": document_records,
        "document_ids": document_ids,
        "fingerprint": fingerprint,
        "stats": stats
    }


def load_pdf_workspace_index(
    user_id: int,
    workspace_id: int,
    api_key: Optional[str] = None
) -> FAISS:
    """
    Load a previously saved FAISS index.

    Verifies workspace ownership and checks that
    the stored PDFs still match the index fingerprint.
    """

    import db_manager

    _get_owned_workspace(user_id, workspace_id)

    index_dir, manifest_path = _get_pdf_workspace_paths(
        user_id,
        workspace_id
    )

    manifest = _read_workspace_manifest(manifest_path)

    if not manifest:
        raise FileNotFoundError(
            "No saved PDF index found. Index the workspace first."
        )

    if (
        manifest.get("user_id") != int(user_id)
        or manifest.get("workspace_id") != int(workspace_id)
    ):
        raise ValueError(
            "PDF index ownership validation failed."
        )

    stored_files = []

    for document_id in manifest.get("document_ids", []):

        record = db_manager.get_pdf_document(
            user_id,
            workspace_id,
            int(document_id)
        )

        if not record:
            raise ValueError(
                "A document linked to this index no longer exists."
            )

        file_path = db_manager.get_pdf_file_path(
            user_id,
            workspace_id,
            int(document_id)
        )

        if not file_path or not os.path.isfile(file_path):
            raise FileNotFoundError(
                f"Stored PDF is missing: {record.get('original_name')}"
            )

        with open(file_path, "rb") as file:
            pdf_bytes = file.read()

        stored_files.append((
            record["original_name"],
            pdf_bytes
        ))

    current_fingerprint = calculate_document_fingerprint(
        stored_files,
        int(manifest["chunk_size"]),
        int(manifest["chunk_overlap"])
    )

    if current_fingerprint != manifest.get("fingerprint"):
        raise ValueError(
            "PDF files or indexing settings have changed. "
            "Please rebuild the workspace index."
        )

    if not os.path.isdir(index_dir):
        raise FileNotFoundError(
            "Saved FAISS index files are missing."
        )

    embeddings = get_embeddings(api_key)

    try:
        return FAISS.load_local(
            index_dir,
            embeddings,
            allow_dangerous_deserialization=True
        )

    except Exception as exc:
        raise RuntimeError(
            f"Could not load the saved PDF index: {exc}"
        ) from exc


def retrieve_pdf_workspace_question(
    user_id: int,
    workspace_id: int,
    question: str,
    api_key: Optional[str] = None,
    k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY
) -> dict:
    """
    Retrieve PDF context and save the user's question
    in that workspace's permanent chat history.
    """

    import db_manager

    _get_owned_workspace(user_id, workspace_id)

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    vector_store = load_pdf_workspace_index(
        user_id,
        workspace_id,
        api_key
    )

    retrieval = retrieve_relevant_chunks(
        vector_store,
        question,
        k=k,
        min_similarity=min_similarity
    )

    citations = format_citations(
        retrieval["matches"]
    )

    # Save the question and retrieval metadata.
    saved = db_manager.save_pdf_chat_message(
        user_id=user_id,
        workspace_id=workspace_id,
        role="user",
        message=question,
        metadata={
            "type": "pdf_question",
            "citations": citations,
            "best_similarity": retrieval["best_similarity"],
            "found": retrieval["found"]
        }
    )

    if not saved:
        raise RuntimeError(
            "Could not save the question in PDF chat history."
        )

    retrieval["citations"] = citations
    retrieval["workspace_id"] = workspace_id

    return retrieval


def save_pdf_workspace_answer(
    user_id: int,
    workspace_id: int,
    answer: str,
    citations: Optional[list[dict]] = None,
    used_general_knowledge: bool = False
) -> bool:
    """
    Save the AI's answer in the same PDF workspace chat.

    The calling chat layer should provide the generated answer.
    """

    import db_manager

    _get_owned_workspace(user_id, workspace_id)

    if not answer or not answer.strip():
        raise ValueError("Assistant answer cannot be empty.")

    return db_manager.save_pdf_chat_message(
        user_id=user_id,
        workspace_id=workspace_id,
        role="assistant",
        message=answer.strip(),
        metadata={
            "type": "pdf_answer",
            "citations": citations or [],
            "used_general_knowledge": bool(
                used_general_knowledge
            )
        }
    )


def get_pdf_workspace_history(
    user_id: int,
    workspace_id: int,
    limit: int = 200
) -> list[dict]:
    """Return persistent chat history for one PDF workspace."""

    import db_manager

    _get_owned_workspace(user_id, workspace_id)

    return db_manager.get_pdf_chat_history(
        user_id,
        workspace_id,
        limit=limit
    )


def build_pdf_answer_prompt(
    question: str,
    retrieval: dict
) -> str:
    """
    Build a grounded prompt for the answer-generation model.

    This function does not call an LLM.
    The chat layer sends the returned prompt to its model.
    """

    if not retrieval.get("found"):
        return f"""
The user's question is:

{question}

No sufficiently relevant information was found in the
uploaded PDF workspace.

Answer using general knowledge only if you can do so reliably.
Clearly begin your response with:
"PDF में इसका पर्याप्त उत्तर नहीं मिला — सामान्य जानकारी के आधार पर:"

Do not invent PDF citations.
If uncertain, say so.
"""

    return f"""
You are ARHA, an academic PDF assistant.

Answer the user's question using the retrieved PDF context.

USER QUESTION:
{question}

RETRIEVED PDF CONTEXT:
{retrieval.get("context", "")}

STRICT RULES:
1. Prefer information from the uploaded PDFs.
2. Do not invent facts or citations.
3. Cite claims using [filename, Page N].
4. If the PDFs do not fully answer the question, clearly
   distinguish PDF-supported information from general knowledge.
5. If you add general knowledge, label that part explicitly.
6. Explain clearly and directly.
7. Do not claim that a source says something unless it
   is supported by the retrieved context.
"""