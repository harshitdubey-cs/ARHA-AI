
import os
import sqlite3
from typing import Optional

import db_manager
import secrets
import uuid

# --------------------------------------------------
# ROLE CONFIGURATION
# --------------------------------------------------

def _get_teacher_emails() -> set[str]:
    """
    Teacher accounts are controlled internally.
    Public registration cannot select the teacher role.
    """
    raw = os.getenv("ARHA_TEACHER_EMAILS", "")

    return {
        email.strip().lower()
        for email in raw.split(",")
        if email.strip()
    }


# --------------------------------------------------
# DATABASE MIGRATION
# --------------------------------------------------

def ensure_auth_schema() -> None:
    """
    Safely adds the role column to existing users table.
    Existing users and passwords remain unchanged.
    """
    db_manager.initialize_database()
    with db_manager.get_connection() as conn:
        columns = {
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(users)"
            ).fetchall()
        }

        if "role" not in columns:
            conn.execute("""
                ALTER TABLE users
                ADD COLUMN role TEXT NOT NULL DEFAULT 'user'
            """)

        # Normalize invalid or empty roles.
        conn.execute("""
            UPDATE users
            SET role = 'user'
            WHERE role IS NULL
               OR role NOT IN ('user', 'teacher', 'demo')
        """)


# --------------------------------------------------
# INTERNAL USER HELPERS
# --------------------------------------------------

def _get_user_by_email(email: str) -> Optional[dict]:
    email = email.strip().lower()

    with db_manager.get_connection() as conn:
        row = conn.execute("""
            SELECT id, username, email, created_at, role
            FROM users
            WHERE email = ?
            LIMIT 1
        """, (email,)).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
        "role": row["role"] or "user",
    }


def _apply_teacher_allowlist(email: str) -> None:
    """
    Only internally allowlisted emails can receive teacher access.
    """

    if email.strip().lower() not in _get_teacher_emails():
        return

    with db_manager.get_connection() as conn:
        conn.execute("""
            UPDATE users
            SET role = 'teacher'
            WHERE email = ?
        """, (email.strip().lower(),))


# --------------------------------------------------
# REGISTRATION
# --------------------------------------------------

def register_account(
    username: str,
    email: str,
    password: str
) -> dict:

    ensure_auth_schema()

    username = username.strip()
    email = email.strip().lower()

    if not username or not email or not password:
        return {
            "success": False,
            "message": "Please complete all required fields."
        }

    if len(password) < 8:
        return {
            "success": False,
            "message": "Password must contain at least 8 characters."
        }

    if len(password) > 256:
        return {
            "success": False,
            "message": "Password is too long."
        }

    result = db_manager.register_user(
        username=username,
        email=email,
        password=password
    )

    if not result.get("success"):
        return result

    # Normal users receive the default role.
    # Teacher promotion is controlled by internal allowlist.
    _apply_teacher_allowlist(email)

    return {
        "success": True,
        "message": "Account created successfully."
    }


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

def login_user(
    username_or_email: str,
    password: str
) -> dict:

    ensure_auth_schema()

    if not username_or_email.strip() or not password:
        return {
            "success": False,
            "message": "Please enter your login details."
        }

    authenticated = db_manager.authenticate_user(
        username_or_email,
        password
    )

    if not authenticated:
        return {
            "success": False,
            "message": "Incorrect username/email or password."
        }

    email = authenticated["email"].strip().lower()

    # Apply internally configured teacher access.
    _apply_teacher_allowlist(email)

    user = _get_user_by_email(email)

    if not user:
        return {
            "success": False,
            "message": "Unable to load your account."
        }

    return {
        "success": True,
        "message": "Login successful.",
        "user": user
    }


# --------------------------------------------------
# CURRENT USER
# --------------------------------------------------

def get_user(user_id: int) -> Optional[dict]:
    ensure_auth_schema()

    with db_manager.get_connection() as conn:
        row = conn.execute("""
            SELECT id, username, email, created_at, role
            FROM users
            WHERE id = ?
            LIMIT 1
        """, (user_id,)).fetchone()

    if row is None:
        return None

    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
        "role": row["role"] or "user",
    }


# --------------------------------------------------
# PERMISSION CHECKS
# --------------------------------------------------

def is_teacher(user: Optional[dict]) -> bool:
    if not user:
        return False

    return user.get("role") == "teacher"


def can_access_page(
    user: Optional[dict],
    page: str
) -> bool:

    if not user:
        return False

    teacher_pages = {
        "Copy Checker",
        "Student Management"
    }

    if page in teacher_pages:
        return is_teacher(user)

    return True


# --------------------------------------------------
# LOGOUT
# --------------------------------------------------

def logout_user() -> None:
    """
    Clears authentication-related Streamlit session data.
    """

    import streamlit as st

    st.session_state.user = None
    st.session_state.active_page = "Dashboard"


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

def auth_health_check() -> dict:
    try:
        ensure_auth_schema()

        return {
            "status": "ready",
            "role_migration": "complete",
            "registration": "available",
            "login": "available"
        }

    except Exception as exc:
        return {
            "status": "error",
            "message": str(exc)
        }


# Run safe migration when module is imported.
ensure_auth_schema()

# ==========================================================
# ARHA RECRUITER DEMO - ROLE & ACCESS CONTROL
# ==========================================================

def is_demo(user: Optional[dict]) -> bool:
    """Check whether the current account is a recruiter demo."""
    return bool(user and user.get("role") == "demo")


def create_demo_account() -> dict:
    """
    Create an isolated recruiter demo account.
    Uses db_manager's unique demo account creator.
    """
    import db_manager

    result = db_manager.create_demo_user()

    if not result.get("success"):
        return result

    return {
        "success": True,
        "message": "Recruiter Demo ready.",
        "user": result["user"]
    }


def can_access_page(
    user: Optional[dict],
    page: str
) -> bool:
    """
    Enforce role-based page access.
    Demo users can access teacher features only
    inside their own isolated account.
    """
    if not user:
        return False

    teacher_pages = {
        "Copy Checker",
        "Student Management"
    }

    if page in teacher_pages:
        return is_teacher(user) or is_demo(user)

    return True


def get_user_role(user: Optional[dict]) -> str:
    """Return the current user's role safely."""
    if not user:
        return "guest"

    role = user.get("role", "user")

    if role not in {"user", "teacher", "demo"}:
        return "user"

    return role
