# ARHA AI — Academic & Multimodal Document Workspace

ARHA AI is a full-stack Python and Streamlit application built for document-grounded Q&A, automated handwritten exam evaluation, and multi-model reasoning.

## Key Features

- **Multimodal PDF RAG Studio:** Extracts page-level text via PyMuPDF, builds persistent L2-normalized FAISS indexes using Gemini embeddings, and answers queries with source/page citations and cross-document conflict checks.
- **Automated Exam Copy-Checker:** Parses question papers automatically and evaluates multi-page handwritten answer sheets (MCQs, fill-in-the-blanks, theory, and numericals) with configurable step-marking rules.
- **Multi-Model Council & Debate:** Queries multiple LLMs concurrently using `ThreadPoolExecutor` and synthesizes a final response through a judge step.
- **Privacy Shield & Voice Tools:** Local regex-based PII redaction before external API calls, Whisper speech-to-text, and Mermaid.js mind-map generation.
- **Role-Based Persistence:** SQLite database with PBKDF2-HMAC-SHA256 password hashing, per-user workspace isolation, and an isolated recruiter demo mode.

## Local Setup

1. Install dependencies: `pip install -r requirements.txt`
2. Configure environment variables in `.env` (`GROQ_API_KEY`, `GOOGLE_API_KEY`, `ARHA_TEACHER_EMAILS`)
3. Run the application: `streamlit run app.py`
