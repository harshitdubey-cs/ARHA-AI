
"""
ARHA - Database Manager
-----------------------
Persistent storage for:
1. Teacher authentication
2. Normal AI chat sessions and messages
3. PDF workspaces, documents and conversations
4. Students and permanent subject-wise chats
5. Copy-checking / grading records
6. AI response cache

Security:
- PBKDF2-HMAC-SHA256 password hashing.
- Parameterized SQL queries.
- Separate SQLite connection per operation.
- Teacher ownership checks on student and PDF data.
- Safe server-generated PDF filenames.
- Additive, backward-compatible database initialization.
"""

import os
import re
import json
import uuid
import hmac
import hashlib
import secrets
import sqlite3

from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional, Any


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = Path(
    os.getenv("ARHA_DATA_DIR", str(BASE_DIR / "data"))
)

DB_PATH = DATA_DIR / "arha.db"

PDF_STORAGE_DIR = DATA_DIR / "pdf_documents"

PBKDF2_ITERATIONS = 600_000
SALT_LENGTH = 32

MAX_PDF_BYTES = 50 * 1024 * 1024


# ==================================================
# COMMON HELPERS
# ==================================================

def utc_now() -> str:
    """Return timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def serialize_json(value: Any) -> str:
    """Safely serialize Python data."""

    return json.dumps(
        value,
        ensure_ascii=False,
        default=str
    )


def deserialize_json(value: Optional[str], default=None):
    """Safely deserialize JSON."""

    if not value:
        return default

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return default


def ensure_database_directory():
    """Create required storage directories."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PDF_STORAGE_DIR.mkdir(parents=True, exist_ok=True)


def normalize_subject(subject: str) -> tuple[str, str]:
    """Return display name and normalized subject key."""

    if not isinstance(subject, str):
        raise ValueError("Subject must be a string.")

    display_name = " ".join(subject.strip().split())

    if not display_name:
        raise ValueError("Subject is required.")

    if len(display_name) > 100:
        raise ValueError("Subject name is too long.")

    return display_name, display_name.casefold()


def safe_filename_extension(filename: str) -> str:
    """Return a safe extension without trusting the filename."""

    suffix = Path(str(filename)).suffix.lower()

    if suffix not in (".pdf",):
        raise ValueError("Only PDF documents are supported.")

    return ".pdf"


# ==================================================
# DATABASE CONNECTION
# ==================================================

@contextmanager
def get_connection():
    """
    Create a fresh SQLite connection.

    Commits on success, rolls back on failure,
    and always closes the connection.
    """

    ensure_database_directory()

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=30,
        check_same_thread=True
    )

    connection.row_factory = sqlite3.Row

    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")

        yield connection

        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


# ==================================================
# DATABASE INITIALIZATION AND MIGRATION
# ==================================================

def initialize_database() -> bool:
    """
    Create all tables and indexes.

    Existing tables and records are preserved.
    Safe to execute repeatedly.
    """

    with get_connection() as conn:

        # --------------------------------------------------
        # TEACHER / USER ACCOUNTS
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                username TEXT NOT NULL UNIQUE,

                email TEXT NOT NULL UNIQUE,

                password_hash TEXT NOT NULL,

                password_salt TEXT NOT NULL,

                created_at TEXT NOT NULL
            )
        """)

        # --------------------------------------------------
        # NORMAL AI CHAT
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                session_id TEXT NOT NULL,

                title TEXT NOT NULL DEFAULT 'New Chat',

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                UNIQUE(user_id, session_id),

                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # Original table retained for backward compatibility.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                session_id TEXT NOT NULL,

                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant')),

                message TEXT NOT NULL,

                created_at TEXT NOT NULL,

                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # Backfill session metadata for existing chats.
        conn.execute("""
            INSERT OR IGNORE INTO chat_sessions (
                user_id,
                session_id,
                title,
                created_at,
                updated_at
            )
            SELECT
                user_id,
                session_id,
                'Previous Chat',
                MIN(created_at),
                MAX(created_at)
            FROM chat_history
            GROUP BY user_id, session_id
        """)

        # --------------------------------------------------
        # PDF WORKSPACES
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_workspaces (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                user_id INTEGER NOT NULL,

                workspace_key TEXT NOT NULL UNIQUE,

                title TEXT NOT NULL DEFAULT 'PDF Workspace',

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                FOREIGN KEY(user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # Documents belonging to a PDF workspace.
        # A workspace may contain multiple PDFs.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_documents (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                workspace_id INTEGER NOT NULL,

                original_name TEXT NOT NULL,

                stored_path TEXT NOT NULL,

                file_size INTEGER NOT NULL,

                sha256 TEXT NOT NULL,

                page_count INTEGER,

                uploaded_at TEXT NOT NULL,

                is_active INTEGER NOT NULL DEFAULT 1,

                FOREIGN KEY(workspace_id)
                    REFERENCES pdf_workspaces(id)
                    ON DELETE CASCADE
            )
        """)

        # Independent PDF conversation history.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS pdf_chat_messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                workspace_id INTEGER NOT NULL,

                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant', 'system')),

                message TEXT NOT NULL,

                metadata_json TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY(workspace_id)
                    REFERENCES pdf_workspaces(id)
                    ON DELETE CASCADE
            )
        """)

        # --------------------------------------------------
        # STUDENT MANAGEMENT
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS students (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                teacher_user_id INTEGER NOT NULL,

                name TEXT NOT NULL,

                roll_number TEXT,

                class_name TEXT,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                is_archived INTEGER NOT NULL DEFAULT 0,

                UNIQUE(teacher_user_id, roll_number),

                FOREIGN KEY(teacher_user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE
            )
        """)

        # --------------------------------------------------
        # PERMANENT STUDENT-SUBJECT CHATS
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_subject_chats (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                teacher_user_id INTEGER NOT NULL,

                student_id INTEGER NOT NULL,

                subject TEXT NOT NULL,

                subject_key TEXT NOT NULL,

                session_id TEXT NOT NULL UNIQUE,

                created_at TEXT NOT NULL,

                updated_at TEXT NOT NULL,

                UNIQUE(student_id, subject_key),

                FOREIGN KEY(teacher_user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE,

                FOREIGN KEY(student_id)
                    REFERENCES students(id)
                    ON DELETE CASCADE
            )
        """)

        # Student-subject conversation messages.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS student_subject_messages (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                chat_id INTEGER NOT NULL,

                role TEXT NOT NULL
                    CHECK(role IN ('teacher', 'assistant', 'system')),

                message TEXT NOT NULL,

                message_type TEXT NOT NULL DEFAULT 'text',

                metadata_json TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY(chat_id)
                    REFERENCES student_subject_chats(id)
                    ON DELETE CASCADE
            )
        """)

        # --------------------------------------------------
        # COPY CHECKING / GRADING RECORDS
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS grading_records (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                teacher_user_id INTEGER NOT NULL,

                student_id INTEGER NOT NULL,

                chat_id INTEGER NOT NULL,

                subject TEXT NOT NULL,

                file_name TEXT NOT NULL,

                total_awarded REAL NOT NULL,

                total_maximum REAL NOT NULL,

                percentage REAL NOT NULL,

                step_marking INTEGER NOT NULL DEFAULT 1,

                result_json TEXT NOT NULL,

                teacher_notes TEXT,

                submission_path TEXT,

                created_at TEXT NOT NULL,

                FOREIGN KEY(teacher_user_id)
                    REFERENCES users(id)
                    ON DELETE CASCADE,

                FOREIGN KEY(student_id)
                    REFERENCES students(id)
                    ON DELETE CASCADE,

                FOREIGN KEY(chat_id)
                    REFERENCES student_subject_chats(id)
                    ON DELETE CASCADE
            )
        """)

        # --------------------------------------------------
        # AI RESPONSE CACHE
        # --------------------------------------------------

        conn.execute("""
            CREATE TABLE IF NOT EXISTS response_cache (

                cache_key TEXT PRIMARY KEY,

                response TEXT NOT NULL,

                model TEXT,

                created_at TEXT NOT NULL,

                expires_at TEXT
            )
        """)

        # --------------------------------------------------
        # INDEXES
        # --------------------------------------------------

        indexes = [

            """
            CREATE INDEX IF NOT EXISTS
            idx_chat_user_session
            ON chat_history(user_id, session_id)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_chat_sessions_user
            ON chat_sessions(user_id, updated_at)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_pdf_workspace_user
            ON pdf_workspaces(user_id, updated_at)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_pdf_documents_workspace
            ON pdf_documents(workspace_id, is_active)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_pdf_messages_workspace
            ON pdf_chat_messages(workspace_id, id)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_students_teacher
            ON students(teacher_user_id, is_archived)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_subject_chats_student
            ON student_subject_chats(student_id, subject_key)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_subject_messages_chat
            ON student_subject_messages(chat_id, id)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_grading_student_subject
            ON grading_records(student_id, subject, created_at)
            """,

            """
            CREATE INDEX IF NOT EXISTS
            idx_cache_expiry
            ON response_cache(expires_at)
            """
        ]

        for statement in indexes:
            conn.execute(statement)

    return True


# ==================================================
# PASSWORD SECURITY
# ==================================================

def hash_password(password: str) -> tuple[str, str]:
    """Hash a password using PBKDF2-HMAC-SHA256."""

    if not isinstance(password, str):
        raise TypeError("Password must be a string.")

    if len(password) < 8:
        raise ValueError(
            "Password must contain at least 8 characters."
        )

    salt = secrets.token_bytes(SALT_LENGTH)

    hashed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS
    )

    return hashed.hex(), salt.hex()


def verify_password(
    password: str,
    stored_hash: str,
    stored_salt: str
) -> bool:
    """Verify a password against its stored hash."""

    try:

        if not isinstance(password, str):
            return False

        salt = bytes.fromhex(stored_salt)
        expected_hash = bytes.fromhex(stored_hash)

        actual_hash = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            PBKDF2_ITERATIONS
        )

        return hmac.compare_digest(
            actual_hash,
            expected_hash
        )

    except (ValueError, TypeError):
        return False


# ==================================================
# USER REGISTRATION
# ==================================================

def register_user(
    username: str,
    email: str,
    password: str
) -> dict:

    username = username.strip()
    email = email.strip().lower()

    if not username or not email:
        return {
            "success": False,
            "message": "Username and email are required."
        }

    if len(username) > 50 or len(email) > 254:
        return {
            "success": False,
            "message": "Username or email is too long."
        }

    if "@" not in email or "." not in email.rsplit("@", 1)[-1]:
        return {
            "success": False,
            "message": "Please enter a valid email address."
        }

    try:

        password_hash, password_salt = hash_password(password)

        with get_connection() as conn:

            conn.execute("""
                INSERT INTO users (
                    username,
                    email,
                    password_hash,
                    password_salt,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                username,
                email,
                password_hash,
                password_salt,
                utc_now()
            ))

        return {
            "success": True,
            "message": "Account created successfully."
        }

    except sqlite3.IntegrityError:

        return {
            "success": False,
            "message": "Username or email already exists."
        }

    except ValueError as exc:

        return {
            "success": False,
            "message": str(exc)
        }

    except sqlite3.Error:

        return {
            "success": False,
            "message": "Database error during registration."
        }


# ==================================================
# USER LOGIN
# ==================================================

def authenticate_user(
    username_or_email: str,
    password: str
) -> Optional[dict]:

    identifier = username_or_email.strip()

    if not identifier or not password:
        return None

    try:

        with get_connection() as conn:

            user = conn.execute("""
                SELECT *
                FROM users
                WHERE username = ? COLLATE NOCASE
                   OR email = ? COLLATE NOCASE
                LIMIT 1
            """, (
                identifier,
                identifier
            )).fetchone()

        if user is None:
            return None

        if not verify_password(
            password,
            user["password_hash"],
            user["password_salt"]
        ):
            return None

        return {
            "id": user["id"],
            "username": user["username"],
            "email": user["email"],
            "created_at": user["created_at"]
        }

    except sqlite3.Error:
        return None


# ==================================================
# NORMAL AI CHAT
# ==================================================

def create_chat_session(
    user_id: int,
    title: str = "New Chat",
    session_id: Optional[str] = None
) -> dict:
    """Create a new independent normal chat session."""

    session_id = session_id or str(uuid.uuid4())

    now = utc_now()

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO chat_sessions (
                user_id,
                session_id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            session_id,
            title.strip() or "New Chat",
            now,
            now
        ))

    return {
        "session_id": session_id,
        "title": title,
        "created_at": now
    }


def update_chat_session_title(
    user_id: int,
    session_id: str,
    title: str
) -> bool:

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE chat_sessions
            SET title = ?, updated_at = ?
            WHERE user_id = ? AND session_id = ?
        """, (
            title.strip() or "New Chat",
            utc_now(),
            user_id,
            session_id
        ))

    return cursor.rowcount > 0


def save_chat_message(
    user_id: int,
    session_id: str,
    role: str,
    message: str
) -> bool:
    """Save a normal AI chat message."""

    if role not in ("user", "assistant"):
        raise ValueError("Invalid chat role.")

    if not session_id or not message:
        return False

    now = utc_now()

    try:

        with get_connection() as conn:

            conn.execute("""
                INSERT OR IGNORE INTO chat_sessions (
                    user_id,
                    session_id,
                    title,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, 'New Chat', ?, ?)
            """, (
                user_id,
                session_id,
                now,
                now
            ))

            conn.execute("""
                INSERT INTO chat_history (
                    user_id,
                    session_id,
                    role,
                    message,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                user_id,
                session_id,
                role,
                message,
                now
            ))

            conn.execute("""
                UPDATE chat_sessions
                SET updated_at = ?
                WHERE user_id = ? AND session_id = ?
            """, (
                now,
                user_id,
                session_id
            ))

        return True

    except sqlite3.Error:
        return False


def get_chat_history(
    user_id: int,
    session_id: str,
    limit: int = 100
) -> list[dict]:

    limit = max(1, min(int(limit), 1000))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT id, role, message, created_at
            FROM chat_history
            WHERE user_id = ? AND session_id = ?
            ORDER BY id ASC
            LIMIT ?
        """, (
            user_id,
            session_id,
            limit
        )).fetchall()

    return [dict(row) for row in rows]


def get_user_sessions(
    user_id: int,
    limit: int = 50
) -> list[dict]:

    limit = max(1, min(int(limit), 200))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                s.session_id,
                s.title,
                s.created_at AS started_at,
                s.updated_at AS last_activity,
                COUNT(h.id) AS message_count

            FROM chat_sessions s

            LEFT JOIN chat_history h
                ON h.user_id = s.user_id
               AND h.session_id = s.session_id

            WHERE s.user_id = ?

            GROUP BY s.session_id

            ORDER BY s.updated_at DESC

            LIMIT ?
        """, (
            user_id,
            limit
        )).fetchall()

    return [dict(row) for row in rows]


def delete_chat_session(
    user_id: int,
    session_id: str
) -> bool:

    try:

        with get_connection() as conn:

            conn.execute("""
                DELETE FROM chat_history
                WHERE user_id = ? AND session_id = ?
            """, (
                user_id,
                session_id
            ))

            conn.execute("""
                DELETE FROM chat_sessions
                WHERE user_id = ? AND session_id = ?
            """, (
                user_id,
                session_id
            ))

        return True

    except sqlite3.Error:
        return False


# ==================================================
# PDF WORKSPACES
# ==================================================

def create_pdf_workspace(
    user_id: int,
    title: str = "PDF Workspace"
) -> dict:
    """Create an independent PDF workspace."""

    workspace_key = str(uuid.uuid4())
    now = utc_now()

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT INTO pdf_workspaces (
                user_id,
                workspace_key,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            user_id,
            workspace_key,
            title.strip() or "PDF Workspace",
            now,
            now
        ))

        workspace_id = cursor.lastrowid

    return get_pdf_workspace(user_id, workspace_id)


def get_pdf_workspace(
    user_id: int,
    workspace_id: int
) -> Optional[dict]:
    """Get a workspace and its document metadata."""

    with get_connection() as conn:

        workspace = conn.execute("""
            SELECT *
            FROM pdf_workspaces
            WHERE id = ? AND user_id = ?
        """, (
            workspace_id,
            user_id
        )).fetchone()

        if workspace is None:
            return None

        documents = conn.execute("""
            SELECT
                id,
                original_name,
                file_size,
                sha256,
                page_count,
                uploaded_at,
                is_active
            FROM pdf_documents
            WHERE workspace_id = ?
            ORDER BY id ASC
        """, (
            workspace_id,
        )).fetchall()

    result = dict(workspace)
    result["documents"] = [dict(row) for row in documents]

    return result


def list_pdf_workspaces(
    user_id: int,
    limit: int = 100
) -> list[dict]:

    limit = max(1, min(int(limit), 500))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                w.id,
                w.workspace_key,
                w.title,
                w.created_at,
                w.updated_at,
                COUNT(DISTINCT d.id) AS document_count,
                COUNT(DISTINCT m.id) AS message_count

            FROM pdf_workspaces w

            LEFT JOIN pdf_documents d
                ON d.workspace_id = w.id

            LEFT JOIN pdf_chat_messages m
                ON m.workspace_id = w.id

            WHERE w.user_id = ?

            GROUP BY w.id

            ORDER BY w.updated_at DESC

            LIMIT ?
        """, (
            user_id,
            limit
        )).fetchall()

    return [dict(row) for row in rows]


def update_pdf_workspace_title(
    user_id: int,
    workspace_id: int,
    title: str
) -> bool:

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE pdf_workspaces
            SET title = ?, updated_at = ?
            WHERE id = ? AND user_id = ?
        """, (
            title.strip() or "PDF Workspace",
            utc_now(),
            workspace_id,
            user_id
        ))

    return cursor.rowcount > 0


def delete_pdf_workspace(
    user_id: int,
    workspace_id: int
) -> bool:
    """
    Delete a workspace and its database records.

    Also deletes its stored PDF files.
    """

    try:

        with get_connection() as conn:

            workspace = conn.execute("""
                SELECT id
                FROM pdf_workspaces
                WHERE id = ? AND user_id = ?
            """, (
                workspace_id,
                user_id
            )).fetchone()

            if workspace is None:
                return False

            documents = conn.execute("""
                SELECT stored_path
                FROM pdf_documents
                WHERE workspace_id = ?
            """, (
                workspace_id
            )).fetchall()

            # Remove database records first.
            conn.execute("""
                DELETE FROM pdf_workspaces
                WHERE id = ? AND user_id = ?
            """, (
                workspace_id,
                user_id
            ))

        # Remove files after successful database commit.
        for document in documents:
            try:
                path = (DATA_DIR / document["stored_path"]).resolve()

                if path.is_relative_to(DATA_DIR.resolve()):
                    path.unlink(missing_ok=True)

            except (OSError, ValueError):
                pass

        return True

    except sqlite3.Error:
        return False


# ==================================================
# PDF DOCUMENT STORAGE
# ==================================================

def save_pdf_document(
    user_id: int,
    workspace_id: int,
    original_name: str,
    file_bytes: bytes,
    page_count: Optional[int] = None
) -> dict:
    """
    Persist a PDF file and register its metadata.

    The filename on disk is generated by ARHA.
    The original filename is stored only as metadata.
    """

    if not isinstance(file_bytes, bytes) or not file_bytes:
        raise ValueError("The uploaded PDF is empty or invalid.")

    if len(file_bytes) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 50 MB upload limit.")

    safe_filename_extension(original_name)

    if page_count is not None and int(page_count) < 1:
        raise ValueError("Invalid PDF page count.")

    file_hash = hashlib.sha256(file_bytes).hexdigest()

    document_id = str(uuid.uuid4())

    relative_dir = (
        Path("pdf_documents")
        / f"user_{int(user_id)}"
        / f"workspace_{int(workspace_id)}"
    )

    absolute_dir = DATA_DIR / relative_dir
    absolute_dir.mkdir(parents=True, exist_ok=True)

    relative_path = relative_dir / f"{document_id}.pdf"
    absolute_path = DATA_DIR / relative_path

    with get_connection() as conn:

        workspace = conn.execute("""
            SELECT id
            FROM pdf_workspaces
            WHERE id = ? AND user_id = ?
        """, (
            workspace_id,
            user_id
        )).fetchone()

        if workspace is None:
            raise ValueError("PDF workspace not found.")

        # Avoid duplicate uploads inside the same workspace.
        existing = conn.execute("""
            SELECT *
            FROM pdf_documents
            WHERE workspace_id = ?
              AND sha256 = ?
              AND is_active = 1
            LIMIT 1
        """, (
            workspace_id,
            file_hash
        )).fetchone()

        if existing is not None:
            return {
                "success": True,
                "duplicate": True,
                "document": dict(existing)
            }

        # Write to a temporary file before finalizing.
        temporary_path = absolute_path.with_suffix(".tmp")

        try:

            with open(temporary_path, "wb") as file:
                file.write(file_bytes)

            os.replace(temporary_path, absolute_path)

            now = utc_now()

            cursor = conn.execute("""
                INSERT INTO pdf_documents (
                    workspace_id,
                    original_name,
                    stored_path,
                    file_size,
                    sha256,
                    page_count,
                    uploaded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                workspace_id,
                Path(original_name).name,
                relative_path.as_posix(),
                len(file_bytes),
                file_hash,
                int(page_count) if page_count is not None else None,
                now
            ))

            conn.execute("""
                UPDATE pdf_workspaces
                SET updated_at = ?
                WHERE id = ? AND user_id = ?
            """, (
                now,
                workspace_id,
                user_id
            ))

            new_document_id = cursor.lastrowid

        except Exception:

            temporary_path.unlink(missing_ok=True)
            absolute_path.unlink(missing_ok=True)

            raise

    return {
        "success": True,
        "duplicate": False,
        "document": get_pdf_document(
            user_id,
            workspace_id,
            new_document_id
        )
    }


def get_pdf_document(
    user_id: int,
    workspace_id: int,
    document_id: int
) -> Optional[dict]:
    """Get document metadata after checking ownership."""

    with get_connection() as conn:

        row = conn.execute("""
            SELECT
                d.*,
                w.user_id
            FROM pdf_documents d
            JOIN pdf_workspaces w
                ON w.id = d.workspace_id
            WHERE w.user_id = ?
              AND d.workspace_id = ?
              AND d.id = ?
        """, (
            user_id,
            workspace_id,
            document_id
        )).fetchone()

    return dict(row) if row else None


def get_pdf_file_path(
    user_id: int,
    workspace_id: int,
    document_id: int
) -> Optional[Path]:
    """Resolve a stored PDF path safely."""

    document = get_pdf_document(
        user_id,
        workspace_id,
        document_id
    )

    if document is None:
        return None

    path = (
        DATA_DIR / document["stored_path"]
    ).resolve()

    if not path.is_relative_to(DATA_DIR.resolve()):
        raise ValueError("Invalid stored document path.")

    if not path.is_file():
        return None

    return path


def delete_pdf_document(
    user_id: int,
    workspace_id: int,
    document_id: int
) -> bool:

    try:

        with get_connection() as conn:

            row = conn.execute("""
                SELECT d.stored_path
                FROM pdf_documents d
                JOIN pdf_workspaces w
                    ON w.id = d.workspace_id
                WHERE w.user_id = ?
                  AND d.workspace_id = ?
                  AND d.id = ?
            """, (
                user_id,
                workspace_id,
                document_id
            )).fetchone()

            if row is None:
                return False

            conn.execute("""
                DELETE FROM pdf_documents
                WHERE id = ? AND workspace_id = ?
            """, (
                document_id,
                workspace_id
            ))

            conn.execute("""
                UPDATE pdf_workspaces
                SET updated_at = ?
                WHERE id = ? AND user_id = ?
            """, (
                utc_now(),
                workspace_id,
                user_id
            ))

        try:
            path = (DATA_DIR / row["stored_path"]).resolve()

            if path.is_relative_to(DATA_DIR.resolve()):
                path.unlink(missing_ok=True)

        except (OSError, ValueError):
            pass

        return True

    except sqlite3.Error:
        return False


# ==================================================
# PDF CHAT HISTORY
# ==================================================

def save_pdf_chat_message(
    user_id: int,
    workspace_id: int,
    role: str,
    message: str,
    metadata: Optional[dict] = None
) -> bool:
    """Save a message inside a PDF workspace only."""

    if role not in ("user", "assistant", "system"):
        raise ValueError("Invalid PDF chat role.")

    if not message:
        return False

    try:

        with get_connection() as conn:

            workspace = conn.execute("""
                SELECT id
                FROM pdf_workspaces
                WHERE id = ? AND user_id = ?
            """, (
                workspace_id,
                user_id
            )).fetchone()

            if workspace is None:
                return False

            conn.execute("""
                INSERT INTO pdf_chat_messages (
                    workspace_id,
                    role,
                    message,
                    metadata_json,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                workspace_id,
                role,
                message,
                serialize_json(metadata) if metadata is not None else None,
                utc_now()
            ))

            conn.execute("""
                UPDATE pdf_workspaces
                SET updated_at = ?
                WHERE id = ?
            """, (
                utc_now(),
                workspace_id
            ))

        return True

    except sqlite3.Error:
        return False


def get_pdf_chat_history(
    user_id: int,
    workspace_id: int,
    limit: int = 200
) -> list[dict]:

    limit = max(1, min(int(limit), 2000))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                m.id,
                m.role,
                m.message,
                m.metadata_json,
                m.created_at

            FROM pdf_chat_messages m

            JOIN pdf_workspaces w
                ON w.id = m.workspace_id

            WHERE w.user_id = ?
              AND m.workspace_id = ?

            ORDER BY m.id ASC

            LIMIT ?
        """, (
            user_id,
            workspace_id,
            limit
        )).fetchall()

    result = []

    for row in rows:
        item = dict(row)
        item["metadata"] = deserialize_json(
            item.pop("metadata_json"),
            default={}
        )
        result.append(item)

    return result


# ==================================================
# STUDENT MANAGEMENT
# ==================================================

def add_student(
    teacher_user_id: int,
    name: str,
    roll_number: Optional[str] = None,
    class_name: Optional[str] = None
) -> dict:
    """Add a student managed by the logged-in teacher."""

    name = " ".join(str(name).strip().split())

    if not name:
        return {
            "success": False,
            "message": "Student name is required."
        }

    if len(name) > 150:
        return {
            "success": False,
            "message": "Student name is too long."
        }

    roll_number = (
        str(roll_number).strip() or None
        if roll_number is not None
        else None
    )

    class_name = (
        str(class_name).strip() or None
        if class_name is not None
        else None
    )

    now = utc_now()

    try:

        with get_connection() as conn:

            cursor = conn.execute("""
                INSERT INTO students (
                    teacher_user_id,
                    name,
                    roll_number,
                    class_name,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                teacher_user_id,
                name,
                roll_number,
                class_name,
                now,
                now
            ))

            student_id = cursor.lastrowid

        return {
            "success": True,
            "message": "Student added successfully.",
            "student": get_student(
                teacher_user_id,
                student_id
            )
        }

    except sqlite3.IntegrityError:

        return {
            "success": False,
            "message": "This roll number already exists."
        }

    except sqlite3.Error:

        return {
            "success": False,
            "message": "Database error while adding student."
        }


def get_student(
    teacher_user_id: int,
    student_id: int
) -> Optional[dict]:

    with get_connection() as conn:

        row = conn.execute("""
            SELECT *
            FROM students
            WHERE id = ? AND teacher_user_id = ?
        """, (
            student_id,
            teacher_user_id
        )).fetchone()

    return dict(row) if row else None


def list_students(
    teacher_user_id: int,
    include_archived: bool = False
) -> list[dict]:

    query = """
        SELECT *
        FROM students
        WHERE teacher_user_id = ?
    """

    params = [teacher_user_id]

    if not include_archived:
        query += " AND is_archived = 0"

    query += " ORDER BY name COLLATE NOCASE ASC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return [dict(row) for row in rows]


def update_student(
    teacher_user_id: int,
    student_id: int,
    name: Optional[str] = None,
    roll_number: Optional[str] = None,
    class_name: Optional[str] = None
) -> bool:
    """Update only the fields supplied by the teacher."""

    updates = []
    params = []

    if name is not None:

        name = " ".join(name.strip().split())

        if not name:
            raise ValueError("Student name cannot be empty.")

        updates.append("name = ?")
        params.append(name)

    if roll_number is not None:

        updates.append("roll_number = ?")
        params.append(roll_number.strip() or None)

    if class_name is not None:

        updates.append("class_name = ?")
        params.append(class_name.strip() or None)

    if not updates:
        return False

    updates.append("updated_at = ?")
    params.append(utc_now())

    params.extend([student_id, teacher_user_id])

    try:

        with get_connection() as conn:

            cursor = conn.execute(
                f"""
                UPDATE students
                SET {", ".join(updates)}
                WHERE id = ? AND teacher_user_id = ?
                """,
                params
            )

        return cursor.rowcount > 0

    except sqlite3.IntegrityError:
        return False


def archive_student(
    teacher_user_id: int,
    student_id: int
) -> bool:
    """Archive a student without deleting their history."""

    with get_connection() as conn:

        cursor = conn.execute("""
            UPDATE students
            SET is_archived = 1,
                updated_at = ?
            WHERE id = ? AND teacher_user_id = ?
        """, (
            utc_now(),
            student_id,
            teacher_user_id
        ))

    return cursor.rowcount > 0


# ==================================================
# STUDENT SUBJECT CHATS
# ==================================================

def get_or_create_student_subject_chat(
    teacher_user_id: int,
    student_id: int,
    subject: str
) -> dict:
    """
    Return the permanent chat for a student's subject.

    Example:
    Rahul + DBMS always returns the same chat.
    Rahul + OS returns a different chat.
    """

    display_name, subject_key = normalize_subject(subject)

    with get_connection() as conn:

        student = conn.execute("""
            SELECT id
            FROM students
            WHERE id = ? AND teacher_user_id = ?
        """, (
            student_id,
            teacher_user_id
        )).fetchone()

        if student is None:
            raise ValueError("Student not found or access denied.")

        now = utc_now()

        conn.execute("""
            INSERT OR IGNORE INTO student_subject_chats (
                teacher_user_id,
                student_id,
                subject,
                subject_key,
                session_id,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            teacher_user_id,
            student_id,
            display_name,
            subject_key,
            str(uuid.uuid4()),
            now,
            now
        ))

        row = conn.execute("""
            SELECT *
            FROM student_subject_chats
            WHERE teacher_user_id = ?
              AND student_id = ?
              AND subject_key = ?
        """, (
            teacher_user_id,
            student_id,
            subject_key
        )).fetchone()

    return dict(row)


def list_student_subject_chats(
    teacher_user_id: int,
    student_id: int
) -> list[dict]:

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                c.*,
                COUNT(m.id) AS message_count,
                COUNT(DISTINCT g.id) AS submission_count

            FROM student_subject_chats c

            LEFT JOIN student_subject_messages m
                ON m.chat_id = c.id

            LEFT JOIN grading_records g
                ON g.chat_id = c.id

            WHERE c.teacher_user_id = ?
              AND c.student_id = ?

            GROUP BY c.id

            ORDER BY c.updated_at DESC
        """, (
            teacher_user_id,
            student_id
        )).fetchall()

    return [dict(row) for row in rows]


def save_subject_message(
    teacher_user_id: int,
    chat_id: int,
    role: str,
    message: str,
    message_type: str = "text",
    metadata: Optional[dict] = None
) -> bool:
    """Save a message to a student's permanent subject chat."""

    if role not in ("teacher", "assistant", "system"):
        raise ValueError("Invalid student chat role.")

    if not message:
        return False

    with get_connection() as conn:

        chat = conn.execute("""
            SELECT id
            FROM student_subject_chats
            WHERE id = ? AND teacher_user_id = ?
        """, (
            chat_id,
            teacher_user_id
        )).fetchone()

        if chat is None:
            return False

        now = utc_now()

        conn.execute("""
            INSERT INTO student_subject_messages (
                chat_id,
                role,
                message,
                message_type,
                metadata_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            chat_id,
            role,
            message,
            message_type,
            serialize_json(metadata) if metadata is not None else None,
            now
        ))

        conn.execute("""
            UPDATE student_subject_chats
            SET updated_at = ?
            WHERE id = ?
        """, (
            now,
            chat_id
        ))

    return True


def get_subject_chat_history(
    teacher_user_id: int,
    chat_id: int,
    limit: int = 500
) -> list[dict]:

    limit = max(1, min(int(limit), 5000))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                m.id,
                m.role,
                m.message,
                m.message_type,
                m.metadata_json,
                m.created_at

            FROM student_subject_messages m

            JOIN student_subject_chats c
                ON c.id = m.chat_id

            WHERE c.id = ?
              AND c.teacher_user_id = ?

            ORDER BY m.id ASC

            LIMIT ?
        """, (
            chat_id,
            teacher_user_id,
            limit
        )).fetchall()

    result = []

    for row in rows:
        item = dict(row)
        item["metadata"] = deserialize_json(
            item.pop("metadata_json"),
            default={}
        )
        result.append(item)

    return result


# ==================================================
# COPY CHECKING / GRADING RECORDS
# ==================================================

def save_grading_record(
    teacher_user_id: int,
    student_id: int,
    subject: str,
    file_name: str,
    total_awarded: float,
    total_maximum: float,
    result: dict,
    step_marking: bool = True,
    teacher_notes: Optional[str] = None,
    submission_path: Optional[str] = None
) -> dict:
    """
    Save a checked answer sheet.

    Automatically:
    - Finds the permanent student-subject chat.
    - Stores the structured grading result.
    - Adds a grading summary to that chat.
    """

    total_awarded = float(total_awarded)
    total_maximum = float(total_maximum)

    if total_maximum <= 0:
        raise ValueError("Maximum marks must be greater than zero.")

    if total_awarded < 0 or total_awarded > total_maximum:
        raise ValueError("Awarded marks are outside the valid range.")

    if not isinstance(result, dict):
        raise TypeError("Grading result must be a dictionary.")

    display_name, subject_key = normalize_subject(subject)

    percentage = (
        total_awarded / total_maximum
    ) * 100

    now = utc_now()

    result_json = serialize_json(result)

    with get_connection() as conn:

        student = conn.execute("""
            SELECT id
            FROM students
            WHERE id = ? AND teacher_user_id = ?
        """, (
            student_id,
            teacher_user_id
        )).fetchone()

        if student is None:
            raise ValueError("Student not found or access denied.")

        conn.execute("""
            INSERT OR IGNORE INTO student_subject_chats (
                teacher_user_id,
                student_id,
                subject,
                subject_key,
                session_id,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            teacher_user_id,
            student_id,
            display_name,
            subject_key,
            str(uuid.uuid4()),
            now,
            now
        ))

        chat = conn.execute("""
            SELECT id
            FROM student_subject_chats
            WHERE teacher_user_id = ?
              AND student_id = ?
              AND subject_key = ?
        """, (
            teacher_user_id,
            student_id,
            subject_key
        )).fetchone()

        chat_id = chat["id"]

        cursor = conn.execute("""
            INSERT INTO grading_records (
                teacher_user_id,
                student_id,
                chat_id,
                subject,
                file_name,
                total_awarded,
                total_maximum,
                percentage,
                step_marking,
                result_json,
                teacher_notes,
                submission_path,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            teacher_user_id,
            student_id,
            chat_id,
            display_name,
            Path(file_name).name,
            total_awarded,
            total_maximum,
            percentage,
            int(bool(step_marking)),
            result_json,
            teacher_notes,
            submission_path,
            now
        ))

        grading_id = cursor.lastrowid

        summary = (
            f"Answer sheet checked: {Path(file_name).name}\n"
            f"Subject: {display_name}\n"
            f"Marks: {total_awarded:g}/{total_maximum:g}\n"
            f"Percentage: {percentage:.2f}%"
        )

        if teacher_notes:
            summary += f"\nTeacher notes: {teacher_notes}"

        conn.execute("""
            INSERT INTO student_subject_messages (
                chat_id,
                role,
                message,
                message_type,
                metadata_json,
                created_at
            )
            VALUES (?, 'assistant', ?, 'grading_result', ?, ?)
        """, (
            chat_id,
            summary,
            serialize_json({
                "grading_id": grading_id,
                "marks_awarded": total_awarded,
                "maximum_marks": total_maximum,
                "percentage": percentage
            }),
            now
        ))

        conn.execute("""
            UPDATE student_subject_chats
            SET updated_at = ?
            WHERE id = ?
        """, (
            now,
            chat_id
        ))

    return {
        "success": True,
        "grading_id": grading_id,
        "chat_id": chat_id,
        "marks_awarded": total_awarded,
        "maximum_marks": total_maximum,
        "percentage": round(percentage, 2)
    }


def get_student_grading_records(
    teacher_user_id: int,
    student_id: int,
    subject: Optional[str] = None,
    limit: int = 200
) -> list[dict]:

    limit = max(1, min(int(limit), 2000))

    query = """
        SELECT
            id,
            student_id,
            chat_id,
            subject,
            file_name,
            total_awarded,
            total_maximum,
            percentage,
            step_marking,
            teacher_notes,
            submission_path,
            created_at

        FROM grading_records

        WHERE teacher_user_id = ?
          AND student_id = ?
    """

    params = [teacher_user_id, student_id]

    if subject:
        _, subject_key = normalize_subject(subject)
        query += " AND LOWER(subject) = LOWER(?)"
        params.append(subject_key)

    query += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return [dict(row) for row in rows]


def get_grading_record(
    teacher_user_id: int,
    grading_id: int
) -> Optional[dict]:
    """Retrieve a complete grading result."""

    with get_connection() as conn:

        row = conn.execute("""
            SELECT *
            FROM grading_records
            WHERE id = ? AND teacher_user_id = ?
        """, (
            grading_id,
            teacher_user_id
        )).fetchone()

    if row is None:
        return None

    result = dict(row)

    result["result"] = deserialize_json(
        result.pop("result_json"),
        default={}
    )

    return result


# ==================================================
# AI RESPONSE CACHE
# ==================================================

def set_cache(
    cache_key: str,
    response: Any,
    model: str = "unknown",
    ttl_seconds: int = 3600
) -> bool:

    if not cache_key or ttl_seconds <= 0:
        return False

    try:

        serialized_response = serialize_json(response)

        now = datetime.now(timezone.utc)

        expires_at = datetime.fromtimestamp(
            now.timestamp() + ttl_seconds,
            tz=timezone.utc
        ).isoformat()

        with get_connection() as conn:

            conn.execute("""
                INSERT OR REPLACE INTO response_cache (
                    cache_key,
                    response,
                    model,
                    created_at,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                cache_key,
                serialized_response,
                model,
                now.isoformat(),
                expires_at
            ))

        return True

    except (sqlite3.Error, TypeError, ValueError):
        return False


def get_cache(cache_key: str) -> Optional[Any]:

    if not cache_key:
        return None

    now = utc_now()

    with get_connection() as conn:

        row = conn.execute("""
            SELECT response
            FROM response_cache
            WHERE cache_key = ?
              AND (
                    expires_at IS NULL
                    OR expires_at > ?
              )
            LIMIT 1
        """, (
            cache_key,
            now
        )).fetchone()

    if row is None:
        return None

    return deserialize_json(row["response"])


def delete_expired_cache() -> int:

    now = utc_now()

    with get_connection() as conn:

        cursor = conn.execute("""
            DELETE FROM response_cache
            WHERE expires_at IS NOT NULL
              AND expires_at <= ?
        """, (now,))

        return cursor.rowcount


# ==================================================
# DATABASE HEALTH CHECK
# ==================================================

def database_health_check() -> dict:
    """Check SQLite integrity and required tables."""

    try:

        with get_connection() as conn:

            integrity = conn.execute(
                "PRAGMA integrity_check"
            ).fetchone()

            foreign_key_errors = conn.execute(
                "PRAGMA foreign_key_check"
            ).fetchall()

            tables = conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
                ORDER BY name
            """).fetchall()

        return {
            "status": (
                "healthy"
                if integrity[0] == "ok" and not foreign_key_errors
                else "warning"
            ),
            "integrity": integrity[0],
            "foreign_key_errors": len(foreign_key_errors),
            "database_path": str(DB_PATH),
            "tables": [row["name"] for row in tables]
        }

    except sqlite3.Error as exc:

        return {
            "status": "error",
            "message": str(exc)
        }


# ==================================================
# INITIALIZE ON IMPORT
# ==================================================

initialize_database()

# ==================================================
# ARHA ROLE SYSTEM + RECRUITER DEMO SUPPORT
# ==================================================

def ensure_user_role_schema() -> bool:
    """
    Add role support without deleting or modifying
    existing user accounts, passwords or records.
    """

    with get_connection() as conn:

        columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        if "role" not in columns:
            conn.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
            """)

        # Preserve authorized teachers and demo accounts.
        conn.execute("""
            UPDATE users
            SET role = 'user'
            WHERE role IS NULL
               OR role NOT IN ('user', 'teacher', 'demo')
        """)

    return True


def create_demo_user() -> dict:
    """
    Create a unique recruiter demo account.
    Every demo gets an independent user ID and workspace.
    """

    ensure_user_role_schema()

    unique_id = uuid.uuid4().hex

    username = f"ARHA_Demo_{unique_id[:12]}"
    email = f"demo_{unique_id}@arha.local"
    password = secrets.token_urlsafe(32)

    result = register_user(
        username=username,
        email=email,
        password=password
    )

    if not result.get("success"):
        return {
            "success": False,
            "message": result.get("message")
        }

    with get_connection() as conn:

        conn.execute("""
            UPDATE users
            SET role = 'demo'
            WHERE email = ?
        """, (email,))

        row = conn.execute("""
            SELECT id, username, email, created_at, role
            FROM users
            WHERE email = ?
        """, (email,)).fetchone()

    if row is None:
        return {
            "success": False,
            "message": "Could not initialize demo account."
        }

    return {
        "success": True,
        "message": "Recruiter Demo created.",
        "user": dict(row)
    }


# Run role migration automatically on startup.
ensure_user_role_schema()
# ==================================================
# STUDY TOOLS PERSISTENT HISTORY
# ==================================================

def save_study_history_item(
    user_id: int,
    mode: str,
    topic: str,
    level: str,
    item_type: str,
    data: Any
) -> bool:
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                topic TEXT NOT NULL,
                level TEXT NOT NULL,
                item_type TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("""
            INSERT INTO study_history (user_id, mode, topic, level, item_type, data_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            int(user_id),
            mode,
            topic,
            level,
            item_type,
            serialize_json(data),
            utc_now()
        ))
    return True

def get_study_history(user_id: int, limit: int = 30) -> list[dict]:
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                topic TEXT NOT NULL,
                level TEXT NOT NULL,
                item_type TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        rows = conn.execute("""
            SELECT id, mode, topic, level, item_type, data_json, created_at
            FROM study_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (int(user_id), int(limit))).fetchall()

    result = []
    for r in rows:
        item = dict(r)
        item["data"] = deserialize_json(item.pop("data_json"), default={})
        result.append(item)
    return result

def clear_study_history(user_id: int) -> bool:
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS study_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                topic TEXT NOT NULL,
                level TEXT NOT NULL,
                item_type TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        conn.execute("DELETE FROM study_history WHERE user_id = ?", (int(user_id),))
    return True
# ==================================================
# STUDY TOOLS PERSISTENT HISTORY
# ==================================================

def _ensure_study_history_table(conn) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS study_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            mode TEXT NOT NULL,
            topic TEXT NOT NULL,
            level TEXT NOT NULL,
            item_type TEXT NOT NULL,
            data_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
        )
    """)

def save_study_history_item(
    user_id: int,
    mode: str,
    topic: str,
    level: str,
    item_type: str,
    data: Any
) -> bool:
    with get_connection() as conn:
        _ensure_study_history_table(conn)
        conn.execute("""
            INSERT INTO study_history (user_id, mode, topic, level, item_type, data_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            int(user_id),
            mode,
            topic,
            level,
            item_type,
            serialize_json(data),
            utc_now()
        ))
    return True

def get_study_history(user_id: int, limit: int = 30) -> list[dict]:
    with get_connection() as conn:
        _ensure_study_history_table(conn)
        rows = conn.execute("""
            SELECT id, mode, topic, level, item_type, data_json, created_at
            FROM study_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
        """, (int(user_id), int(limit))).fetchall()

    result = []
    for r in rows:
        item = dict(r)
        item["data"] = deserialize_json(item.pop("data_json"), default={})
        result.append(item)
    return result

def clear_study_history(user_id: int) -> bool:
    with get_connection() as conn:
        _ensure_study_history_table(conn)
        conn.execute("DELETE FROM study_history WHERE user_id = ?", (int(user_id),))
    return True
