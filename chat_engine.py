
"""
ARHA - Central Chat Engine
--------------------------
Responsibilities:
1. Groq-powered AI chat
2. Token-by-token response streaming
3. Persistent normal chat history
4. PDF-grounded chat using RAG
5. Persistent PDF chat history
6. Configurable AI model and generation settings

Architecture:
    Streamlit UI
        |
        v
    chat_engine.py
        |
        +---- db_manager.py
        |
        +---- rag_engine.py
        |
        +---- Groq API

No automatic paid-model fallback.
No API call is made until a chat function is called.
"""

from __future__ import annotations

import os
from typing import Any, Iterator, Optional, Sequence


# ==================================================
# CONFIGURATION
# ==================================================

DEFAULT_CHAT_MODEL = os.getenv(
    "ARHA_CHAT_MODEL",
    "llama-3.3-70b-versatile"
)

DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS = 4096
DEFAULT_HISTORY_LIMIT = 20

SYSTEM_PROMPT = """
You are ARHA, an intelligent academic and research assistant.

Your responsibilities:
1. Explain concepts clearly and accurately.
2. Help with programming, computer science and academics.
3. Adapt explanations to the user's requested level.
4. Prefer clear examples when teaching.
5. Never invent facts, sources or citations.
6. Admit uncertainty when information is insufficient.
7. Use the language requested by the user.
8. Be helpful, professional and concise unless detail is requested.
"""


# ==================================================
# CUSTOM EXCEPTIONS
# ==================================================

class ChatEngineError(Exception):
    """Raised when the ARHA chat engine encounters an error."""


class APIKeyError(ChatEngineError):
    """Raised when the required API key is missing."""


class ChatHistoryError(ChatEngineError):
    """Raised when chat history operations fail."""


# ==================================================
# API CONFIGURATION
# ==================================================

def get_groq_api_key(
    api_key: Optional[str] = None
) -> str:
    """Resolve Groq API key."""

    if api_key and api_key.strip():
        return api_key.strip()

    key = os.getenv("GROQ_API_KEY")

    if not key:
        try:
            import streamlit as st

            key = st.secrets.get("GROQ_API_KEY")

        except Exception:
            key = None

    if not key:
        raise APIKeyError(
            "Groq API key missing. "
            "Add GROQ_API_KEY to your environment "
            "or Streamlit secrets."
        )

    return str(key).strip()


def get_chat_model(
    model: Optional[str] = None
) -> str:
    """Return the configured chat model."""

    selected_model = (
        model or DEFAULT_CHAT_MODEL
    ).strip()

    if not selected_model:
        raise ChatEngineError(
            "No AI model has been configured."
        )

    return selected_model


def get_groq_client(
    api_key: Optional[str] = None
):
    """Create a Groq client lazily."""

    try:
        from groq import Groq

    except ImportError as exc:
        raise ChatEngineError(
            "Groq SDK is missing. Install requirements.txt."
        ) from exc

    try:
        return Groq(
            api_key=get_groq_api_key(api_key)
        )

    except APIKeyError:
        raise

    except Exception as exc:
        raise ChatEngineError(
            f"Could not initialize Groq client: {exc}"
        ) from exc


# ==================================================
# MESSAGE VALIDATION
# ==================================================

def _validate_message(
    message: str
) -> str:
    """Validate a user or assistant message."""

    if not isinstance(message, str):
        raise TypeError("Message must be a string.")

    cleaned = message.strip()

    if not cleaned:
        raise ValueError("Message cannot be empty.")

    return cleaned


def _normalize_history(
    history: Optional[Sequence[dict]],
    limit: int = DEFAULT_HISTORY_LIMIT
) -> list[dict]:
    """
    Normalize stored chat history into
    Groq-compatible message objects.
    """

    if not history:
        return []

    normalized = []

    for item in list(history)[-limit:]:

        if not isinstance(item, dict):
            continue

        role = item.get("role")
        content = (
            item.get("message")
            or item.get("content")
        )

        if role not in ("user", "assistant"):
            continue

        if not isinstance(content, str):
            continue

        content = content.strip()

        if not content:
            continue

        normalized.append({
            "role": role,
            "content": content
        })

    return normalized


# ==================================================
# STREAMING CORE
# ==================================================

def stream_text(
    messages: Sequence[dict],
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Iterator[str]:
    """
    Stream a Groq response token-by-token.

    This is the central streaming function.
    It does not save chat history.
    """

    if not messages:
        raise ValueError("At least one message is required.")

    if not 0 <= temperature <= 2:
        raise ValueError(
            "Temperature must be between 0 and 2."
        )

    if max_tokens < 1:
        raise ValueError(
            "max_tokens must be positive."
        )

    client = get_groq_client(api_key)
    selected_model = get_chat_model(model)

    try:
        response_stream = client.chat.completions.create(
            model=selected_model,
            messages=list(messages),
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )

        for chunk in response_stream:

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            content = getattr(delta, "content", None)

            if isinstance(content, str) and content:
                yield content

    except ChatEngineError:
        raise

    except Exception as exc:
        raise ChatEngineError(
            f"AI response generation failed: {exc}"
        ) from exc


# ==================================================
# DATABASE HELPERS
# ==================================================

def _get_db_manager():
    """Load database module lazily."""

    try:
        import db_manager
        return db_manager

    except ImportError as exc:
        raise ChatHistoryError(
            "db_manager.py could not be imported."
        ) from exc


def create_normal_chat_session(
    user_id: int,
    title: str = "New Conversation"
):
    """Create a new independent normal chat session."""

    if not user_id:
        raise ValueError("Valid user_id is required.")

    db = _get_db_manager()

    try:
        return db.create_chat_session(
            user_id=user_id,
            title=title
        )

    except Exception as exc:
        raise ChatHistoryError(
            f"Could not create chat session: {exc}"
        ) from exc


def get_normal_chat_history(
    user_id: int,
    session_id: int
) -> list[dict]:
    """Get messages from one normal chat session."""

    db = _get_db_manager()

    try:
        return db.get_chat_history(
            user_id=user_id,
            session_id=session_id
        )

    except Exception as exc:
        raise ChatHistoryError(
            f"Could not load normal chat history: {exc}"
        ) from exc


def get_pdf_chat_history(
    user_id: int,
    workspace_id: int,
    limit: int = 200
) -> list[dict]:
    """Get messages from one PDF workspace."""

    try:
        import rag_engine

        return rag_engine.get_pdf_workspace_history(
            user_id=user_id,
            workspace_id=workspace_id,
            limit=limit
        )

    except Exception as exc:
        raise ChatHistoryError(
            f"Could not load PDF chat history: {exc}"
        ) from exc


# ==================================================
# NORMAL AI CHAT
# ==================================================

def stream_normal_chat(
    user_id: int,
    session_id: int,
    question: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    history_limit: int = DEFAULT_HISTORY_LIMIT,
) -> Iterator[str]:
    """
    Stream a normal AI chat response.

    Workflow:
        1. Load previous history.
        2. Save the new user message.
        3. Generate a streaming response.
        4. Save the completed assistant response.

    Usage:
        st.write_stream(
            stream_normal_chat(...)
        )
    """

    if not user_id or not session_id:
        raise ValueError(
            "user_id and session_id are required."
        )

    question = _validate_message(question)

    db = _get_db_manager()

    # Load previous conversation before saving
    # the new user message.
    history = get_normal_chat_history(
        user_id,
        session_id
    )

    history_messages = _normalize_history(
        history,
        history_limit
    )

    # Persist user message.
    try:
        db.save_chat_message(
            user_id=user_id,
            session_id=session_id,
            role="user",
            message=question
        )

    except Exception as exc:
        raise ChatHistoryError(
            f"Could not save user message: {exc}"
        ) from exc

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    messages.extend(history_messages)

    messages.append({
        "role": "user",
        "content": question
    })

    complete_response = []

    try:
        for token in stream_text(
            messages=messages,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            complete_response.append(token)
            yield token

    except Exception:
        # Do not save an incomplete assistant response.
        raise

    # Save only after successful completion.
    final_answer = "".join(complete_response).strip()

    if final_answer:
        try:
            db.save_chat_message(
                user_id=user_id,
                session_id=session_id,
                role="assistant",
                message=final_answer
            )

        except Exception as exc:
            raise ChatHistoryError(
                "AI response was generated, but saving it "
                f"to chat history failed: {exc}"
            ) from exc


# ==================================================
# PDF CHAT - RETRIEVAL
# ==================================================

def prepare_pdf_chat_question(
    user_id: int,
    workspace_id: int,
    question: str,
    api_key: Optional[str] = None,
    k: int = 4,
    min_similarity: float = 0.35,
) -> dict:
    """
    Retrieve relevant PDF context.

    The user's question is automatically saved
    by rag_engine in the correct PDF workspace.

    Returns:
        retrieval result, citations and answer prompt.
    """

    question = _validate_message(question)

    try:
        import rag_engine

        retrieval = rag_engine.retrieve_pdf_workspace_question(
            user_id=user_id,
            workspace_id=workspace_id,
            question=question,
            api_key=api_key,
            k=k,
            min_similarity=min_similarity,
        )

        prompt = rag_engine.build_pdf_answer_prompt(
            question=question,
            retrieval=retrieval
        )

        return {
            "question": question,
            "retrieval": retrieval,
            "prompt": prompt,
            "citations": retrieval.get("citations", []),
            "found": retrieval.get("found", False),
            "best_similarity": retrieval.get(
                "best_similarity", 0
            ),
        }

    except Exception as exc:
        raise ChatEngineError(
            f"PDF retrieval failed: {exc}"
        ) from exc


# ==================================================
# PDF CHAT - STREAMING ANSWER
# ==================================================

def stream_pdf_chat_answer(
    user_id: int,
    workspace_id: int,
    prepared_question: dict,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> Iterator[str]:
    """
    Generate and stream a PDF-grounded answer.

    The question must first be prepared using
    prepare_pdf_chat_question().

    After successful generation, the answer is
    saved in the same PDF workspace history.
    """

    if not user_id or not workspace_id:
        raise ValueError(
            "user_id and workspace_id are required."
        )

    if not isinstance(prepared_question, dict):
        raise ValueError(
            "Invalid prepared PDF question."
        )

    prompt = prepared_question.get("prompt")

    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError(
            "PDF answer prompt is missing."
        )

    citations = prepared_question.get(
        "citations", []
    )

    retrieval = prepared_question.get(
        "retrieval", {}
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    complete_response = []

    try:
        for token in stream_text(
            messages=messages,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        ):
            complete_response.append(token)
            yield token

    except Exception:
        raise

    final_answer = "".join(complete_response).strip()

    if final_answer:
        try:
            import rag_engine

            rag_engine.save_pdf_workspace_answer(
                user_id=user_id,
                workspace_id=workspace_id,
                answer=final_answer,
                citations=citations,
                used_general_knowledge=not retrieval.get(
                    "found", False
                ),
            )

        except Exception as exc:
            raise ChatHistoryError(
                "AI answer was generated, but saving it "
                f"to PDF history failed: {exc}"
            ) from exc


# ==================================================
# NON-STREAMING UTILITY
# ==================================================

def generate_response(
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
    history: Optional[Sequence[dict]] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """
    Generate a complete response without database persistence.

    Useful for internal AI tasks and future modules.
    """

    question = _validate_message(question)

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(
        _normalize_history(history)
    )

    messages.append({
        "role": "user",
        "content": question
    })

    response = []

    for token in stream_text(
        messages=messages,
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    ):
        response.append(token)

    return "".join(response).strip()


# ==================================================
# ENGINE HEALTH CHECK
# ==================================================

def chat_engine_health_check() -> dict:
    """
    Check local configuration without making an API call.
    """

    try:
        import groq

        return {
            "status": "ready",
            "groq_sdk": getattr(
                groq, "__version__", "installed"
            ),
            "model": DEFAULT_CHAT_MODEL,
            "api_key_configured": bool(
                os.getenv("GROQ_API_KEY")
            ),
            "api_test_performed": False,
        }

    except ImportError:
        return {
            "status": "error",
            "message": "Groq SDK is not installed."
        }
def generate_chat_title(first_message: str) -> str:
    """Generate a concise 3 to 5 word topic title using Groq."""
    prompt = (
        f"Generate a short, clear 3 to 5 word title summarizing this message/topic. "
        f"Do not use quotes, punctuation, or prefixes like 'Title:'.\n\n"
        f"Message: {first_message[:500]}"
    )
    try:
        title = generate_response(
            question=prompt,
            system_prompt="You generate concise 3-5 word conversation titles.",
            temperature=0.2,
            max_tokens=20,
        )
        cleaned = title.strip().strip('"').strip("'").replace("\n", " ")
        return cleaned[:45] if cleaned else first_message[:35]
    except Exception:
        fallback = first_message.strip().replace("\n", " ")
        return (fallback[:40] + "...") if len(fallback) > 40 else (fallback or "New Conversation")
