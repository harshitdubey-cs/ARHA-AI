import streamlit as st
from dotenv import load_dotenv
load_dotenv()

import db_manager
import auth_manager
import chat_engine
import privacy_shield
import json
import inspect
import traceback

@st.cache_resource
def init_once():
    db_manager.initialize_database()
    auth_manager.ensure_auth_schema()
    return True

init_once()

# =========================================================
# 1. APP CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="ARHA AI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)

DEFAULTS = {
    "user": None,
    "theme": "dark",
    "active_page": "Dashboard",
    "chat_session_id": None,
    "pdf_workspace_id": None,
    "pdf_workspace_owner": None,
    "pdf_indexed": False,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 2. THEME AND UI
# =========================================================

def apply_theme():

    if st.session_state.theme == "dark":
        bg = "#0B1020"
        sidebar = "#11182B"
        card = "#151E33"
        text = "#F1F5F9"
        muted = "#9AA8BD"
        border = "#26334D"
    else:
        bg = "#F5F7FC"
        sidebar = "#FFFFFF"
        card = "#FFFFFF"
        text = "#172033"
        muted = "#667085"
        border = "#E3E8F0"

    st.markdown(
        f"""
        <style>
        @keyframes arhaFade {{
            from {{opacity:0; transform:translateY(12px);}}
            to {{opacity:1; transform:translateY(0);}}
        }}

        @keyframes arhaGlow {{
            0%,100% {{box-shadow:0 0 16px rgba(59,130,246,.10);}}
            50% {{box-shadow:0 0 28px rgba(59,130,246,.22);}}
        }}

        .stApp {{
            background:{bg};
            color:{text};
        }}

        [data-testid="stSidebar"] {{
            background:{sidebar};
            border-right:1px solid {border};
        }}

        .arha-brand {{
            font-size:30px;
            font-weight:900;
            letter-spacing:2px;
            color:#65A5FF;
        }}

        .arha-muted {{
            color:{muted};
        }}

        .arha-card {{
            background:{card};
            border:1px solid {border};
            border-radius:16px;
            padding:22px;
            min-height:130px;
            animation:arhaFade .45s ease both;
        }}

        .arha-login-card {{
            padding:30px;
            border:1px solid rgba(100,150,255,.22);
            border-radius:22px;
            background:linear-gradient(
                145deg,
                rgba(25,39,70,.94),
                rgba(12,19,38,.98)
            );
            animation:arhaFade .65s ease both, arhaGlow 5s ease-in-out infinite;
            text-align:center;
        }}

        .arha-login-logo {{
            font-size:46px;
            font-weight:900;
            letter-spacing:3px;
            background:linear-gradient(
                90deg,#60A5FA,#A78BFA,#60A5FA
            );
            -webkit-background-clip:text;
            color:transparent;
        }}

        div.stButton > button {{
            border-radius:10px;
            min-height:40px;
            transition:all .2s ease;
        }}

        div.stButton > button:hover {{
            transform:translateY(-2px);
            border-color:#60A5FA;
        }}

        div[data-testid="stMetric"] {{
            background:{card};
            border:1px solid {border};
            padding:16px;
            border-radius:14px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


apply_theme()


# =========================================================
# 3. COMMON HELPERS AND PERMISSIONS
# =========================================================

def get_current_user():
    return st.session_state.user


def get_current_user_id():
    return int(get_current_user()["id"])


def get_role(user=None):
    user = user or get_current_user()
    return (user or {}).get("role", "user")


def is_demo(user=None):
    return get_role(user) == "demo"


def is_teacher_or_demo(user=None):
    return get_role(user) in ("teacher", "demo")


def can_access_page(user, page):

    if page in ("Copy Checker", "Student Management"):
        return is_teacher_or_demo(user)

    try:
        return bool(auth_manager.can_access_page(user, page))
    except Exception:
        return page in (
            "Dashboard",
            "AI Chat",
            "PDF Studio",
            "Study Tools",
            "Conversations",
            "Settings"
        )


def require_permission(page):

    user = get_current_user()

    if not user or not can_access_page(user, page):
        st.error("You do not have permission to access this feature.")
        st.stop()


def reset_user_workspace():

    st.session_state.chat_session_id = None
    st.session_state.pdf_workspace_id = None
    st.session_state.pdf_workspace_owner = None
    st.session_state.pdf_indexed = False
    st.session_state.active_page = "Dashboard"


def safe_call(function, values):

    """
    Pass only parameters supported by the target function.
    Helps keep compatibility with existing module signatures.
    """

    signature = inspect.signature(function)

    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return function(**values)

    supported = {
        key: value
        for key, value in values.items()
        if key in signature.parameters
    }

    return function(**supported)


# =========================================================
# 4. AUTHENTICATION
# =========================================================

def complete_login(account):

    st.session_state.user = account
    reset_user_workspace()
    st.rerun()


def process_login(identity, password, expected_role):

    if not identity.strip() or not password:
        st.error("Please enter your login details.")
        return

    result = auth_manager.login_user(identity.strip(), password)

    if not result or not result.get("success"):
        st.error(
            result.get("message", "Login failed.")
            if result else "Login failed."
        )
        return

    account = result["user"]
    role = account.get("role", "user")

    if expected_role == "teacher" and role != "teacher":
        st.error("This account is not authorized for Teacher Portal.")
        return

    if expected_role == "user" and role != "user":
        st.error("Please use the correct login portal.")
        return

    complete_login(account)


def show_auth_screen():

    st.markdown(
        """
        <div class="arha-login-card">
            <div class="arha-login-logo">✦ ARHA</div>
            <h2 style="color:#F1F5F9;">
                Intelligence for every workflow.
            </h2>
            <p style="color:#AAB9D0;">
                Your personal AI and academic workspace.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    _, center, _ = st.columns([1, 1.6, 1])

    with center:

        user_tab, teacher_tab, register_tab = st.tabs([
            "Personal User",
            "Teacher Portal",
            "Create Account"
        ])

        with user_tab:

            st.subheader("Personal User Login")

            with st.form("personal_login_form"):

                identity = st.text_input("Email or Username")
                password = st.text_input("Password", type="password")

                submitted = st.form_submit_button(
                    "Sign in as User",
                    use_container_width=True
                )

            if submitted:
                process_login(identity, password, "user")

        with teacher_tab:

            st.subheader("Teacher Portal")

            st.caption(
                "For authorized educators with academic management access."
            )

            with st.form("teacher_login_form"):

                identity = st.text_input("Teacher Email or Username")
                password = st.text_input(
                    "Teacher Password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Enter Teacher Portal",
                    use_container_width=True
                )

            if submitted:
                process_login(identity, password, "teacher")

        with register_tab:

            st.subheader("Create Personal Account")

            with st.form("register_form"):

                username = st.text_input("Username")
                email = st.text_input("Email")
                password = st.text_input("Password", type="password")
                confirm = st.text_input(
                    "Confirm Password",
                    type="password"
                )

                submitted = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

            if submitted:

                if not username.strip() or not email.strip():
                    st.error("Username and email are required.")

                elif password != confirm:
                    st.error("Passwords do not match.")

                else:

                    result = auth_manager.register_account(
                        username.strip(),
                        email.strip(),
                        password
                    )

                    if result.get("success"):
                        st.success(
                            "Account created successfully. "
                            "You can now sign in."
                        )
                    else:
                        st.error(
                            result.get("message", "Registration failed.")
                        )

    st.divider()

    _, demo_col, _ = st.columns([1, 1.6, 1])

    with demo_col:

        st.subheader("Explore ARHA")
        st.caption(
            "Recruiters can explore implemented features using "
            "an isolated demo workspace."
        )

        if st.button(
            "🚀 Launch Full Recruiter Demo",
            type="primary",
            use_container_width=True
        ):

            result = db_manager.create_demo_user()

            if result.get("success"):
                complete_login(result["user"])
            else:
                st.error(
                    result.get("message", "Could not start demo.")
                )


# =========================================================
# 5. CHAT MANAGEMENT
# =========================================================

def create_new_chat():

    session = chat_engine.create_normal_chat_session(
        user_id=get_current_user_id(),
        title="New Conversation"
    )

    st.session_state.chat_session_id = str(session["session_id"])
    st.session_state.active_page = "AI Chat"


def load_chat(session_id):

    st.session_state.chat_session_id = str(session_id)
    st.session_state.active_page = "AI Chat"


def get_current_chat_history():

    session_id = st.session_state.chat_session_id

    if not session_id:
        return []

    return chat_engine.get_normal_chat_history(
        user_id=get_current_user_id(),
        session_id=session_id
    )


def render_chat_history():

    history = get_current_chat_history()

    for item in history:

        role = item.get("role", "assistant")

        if role not in ("user", "assistant"):
            continue

        message = item.get(
            "message",
            item.get("content", "")
        )

        with st.chat_message(role):
            st.markdown(message)


def show_ai_chat():
    import voice_engine
    import council_judge

    user_id = get_current_user_id()

    st.title("✦ ARHA AI")
    st.caption("Your personal AI conversation workspace.")

    if not st.session_state.chat_session_id:
        create_new_chat()
        st.rerun()

    session_id = st.session_state.chat_session_id

    sessions = db_manager.get_user_sessions(
        user_id=user_id,
        limit=200
    )

    owned_ids = {
        str(item["session_id"])
        for item in sessions
    }

    if session_id not in owned_ids:
        st.session_state.chat_session_id = None
        st.rerun()

    current_session = next(
        (
            item for item in sessions
            if str(item["session_id"]) == session_id
        ),
        None
    )

    # Auto-generate topic title if messages exist and title is still default
    if (
        current_session
        and current_session.get("title") in ("New Conversation", "New Chat", "", None)
        and current_session.get("message_count", 0) > 0
    ):
        hist = get_current_chat_history()
        first_user_msg = next((m.get("message", "") for m in hist if m.get("role") == "user"), "")
        if first_user_msg:
            smart_title = chat_engine.generate_chat_title(first_user_msg)
            db_manager.update_chat_session_title(
                user_id=user_id,
                session_id=session_id,
                title=smart_title
            )
            current_session["title"] = smart_title

    edit_flag_key = f"editing_chat_title_{session_id}"

    if current_session:
        col_t1, col_t2 = st.columns([5, 1])
        with col_t1:
            st.subheader(f"💬 {current_session.get('title', 'New Conversation')}")
        with col_t2:
            if st.button("✏️ Rename", key=f"rename_btn_{session_id}", use_container_width=True):
                st.session_state[edit_flag_key] = not st.session_state.get(edit_flag_key, False)
                st.rerun()

        if st.session_state.get(edit_flag_key, False):
            with st.form(key=f"rename_form_{session_id}"):
                new_title = st.text_input(
                    "Enter new conversation title",
                    value=current_session.get("title", "")
                )
                c_save, c_cancel = st.columns(2)
                with c_save:
                    if st.form_submit_button("Save Title", use_container_width=True):
                        if new_title.strip():
                            db_manager.update_chat_session_title(
                                user_id=user_id,
                                session_id=session_id,
                                title=new_title.strip()
                            )
                        st.session_state[edit_flag_key] = False
                        st.rerun()
                with c_cancel:
                    if st.form_submit_button("Cancel", use_container_width=True):
                        st.session_state[edit_flag_key] = False
                        st.rerun()

    with st.expander("⚡ Pro Modes: Voice Input | Supreme Multi-Model Judge | Privacy Shield", expanded=False):
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            use_council = st.toggle(
                "⚖️ Supreme Council Mode (Gemini + Llama + Qwen Judge)",
                value=False,
                key="chat_council_toggle"
            )
        with col_m2:
            use_privacy = st.toggle(
                "🛡️ Privacy Shield (Auto-Mask Phone/Email/Aadhaar)",
                value=True,
                key="chat_privacy_toggle"
            )

        voice_clip = st.audio_input("🎙️ Or ask with your voice", key="chat_voice_input")
        if voice_clip and st.button("Send Voice Question", use_container_width=True, key="send_voice_btn"):
            try:
                with st.spinner("Transcribing voice..."):
                    spoken_q = voice_engine.transcribe_audio(voice_clip.getvalue(), voice_clip.name)
                st.session_state["pending_voice_question"] = spoken_q
                st.rerun()
            except Exception as exc:
                st.error(f"Voice error: {exc}")

    try:
        render_chat_history()
    except Exception:
        st.error("Could not load conversation history.")
        return

    typed_question = st.chat_input("Message ARHA AI...", key="arha_main_chat_input")
    question = st.session_state.pop("pending_voice_question", None) or typed_question

    if question:

        try:
            safe_q, pii_stats = privacy_shield.redact_pii(question, enabled=use_privacy)
            if pii_stats:
                st.toast(f"🛡️ Privacy Shield masked sensitive data: {pii_stats}")

            with st.chat_message("user"):
                st.markdown(safe_q)

            if use_council:
                db_manager.save_chat_message(
                    user_id=user_id,
                    session_id=session_id,
                    role="user",
                    message=safe_q
                )
                with st.chat_message("assistant"):
                    with st.spinner("⚖️ Supreme Council (Gemini + Llama-3 + Qwen) deliberating..."):
                        council_out = council_judge.run_supreme_council(safe_q)
                    st.markdown(council_out["final_verdict"])
                    with st.expander("🔍 View Individual Model Responses"):
                        for m_name, m_ans in council_out["individual_responses"].items():
                            st.markdown(f"**{m_name}:**\n{m_ans}")
                            st.divider()

                db_manager.save_chat_message(
                    user_id=user_id,
                    session_id=session_id,
                    role="assistant",
                    message=council_out["final_verdict"]
                )
            else:
                with st.chat_message("assistant"):
                    st.write_stream(
                        chat_engine.stream_normal_chat(
                            user_id=user_id,
                            session_id=session_id,
                            question=safe_q
                        )
                    )

            st.rerun()

        except Exception as exc:
            st.error(f"ARHA could not complete your request: {exc}")
            print(traceback.format_exc())
# =========================================================
# 6. CONVERSATIONS
# =========================================================

def show_conversations():

    st.title("Conversations")
    st.caption("Your saved personal conversations.")

    sessions = db_manager.get_user_sessions(
        user_id=get_current_user_id(),
        limit=200
    )

    if not sessions:
        st.info("Your conversations will appear here.")
        return

    for session in sessions:

        session_id = str(session["session_id"])

        with st.container(border=True):

            col1, col2, col3 = st.columns([5, 1, 1])

            with col1:
                st.write(f"**{session.get('title', 'New Conversation')}**")
                st.caption(
                    f"Messages: {session.get('message_count', 0)}"
                )

            with col2:

                if st.button("Open", key=f"open_{session_id}"):
                    load_chat(session_id)
                    st.rerun()

            with col3:

                if st.button("Delete", key=f"delete_{session_id}"):

                    deleted = db_manager.delete_chat_session(
                        user_id=get_current_user_id(),
                        session_id=session_id
                    )

                    if deleted:

                        if st.session_state.chat_session_id == session_id:
                            st.session_state.chat_session_id = None

                        st.rerun()


# =========================================================
# 7. PDF WORKSPACE
# =========================================================

def create_new_pdf_workspace():

    user_id = get_current_user_id()

    workspace = db_manager.create_pdf_workspace(
        user_id=user_id,
        title="New PDF Workspace"
    )

    if isinstance(workspace, dict):
        workspace_id = (
            workspace.get("workspace_id")
            or workspace.get("id")
        )
    else:
        workspace_id = workspace

    if workspace_id is None:
        raise RuntimeError("Could not create PDF workspace.")

    st.session_state.pdf_workspace_id = workspace_id
    st.session_state.pdf_workspace_owner = user_id
    st.session_state.pdf_indexed = False
    st.session_state.active_page = "PDF Studio"

    return workspace_id


def load_pdf_workspace(workspace_id):

    st.session_state.pdf_workspace_id = int(workspace_id)
    st.session_state.pdf_workspace_owner = get_current_user_id()
    st.session_state.pdf_indexed = True
    st.session_state.active_page = "PDF Studio"


def get_pdf_workspace():
    user_id = get_current_user_id()
    if (
        st.session_state.pdf_workspace_id
        and st.session_state.pdf_workspace_owner == user_id
    ):
        existing = db_manager.get_pdf_workspace(
            user_id,
            st.session_state.pdf_workspace_id
        )
        if existing:
            return st.session_state.pdf_workspace_id

    return create_new_pdf_workspace()


def show_pdf_studio():
    import rag_engine

    st.title("▤ PDF Studio")

    st.caption(
        "Upload documents, ask questions and compare information "
        "across your PDFs."
    )

    user_id = get_current_user_id()

    try:
        workspace_id = get_pdf_workspace()
    except Exception as error:
        st.error("Could not create your PDF workspace.")
        print("PDF WORKSPACE ERROR:", repr(error))
        return

    ws_info = db_manager.get_pdf_workspace(user_id, workspace_id) or {}
    ws_title = ws_info.get("title", "New PDF Workspace")
    ws_docs = ws_info.get("documents", [])

    col_w1, col_w2, col_w3 = st.columns([4, 1, 1.3])
    with col_w1:
        st.subheader(f"📂 {ws_title}")
        if ws_docs:
            st.caption("Indexed PDFs: " + ", ".join(d["original_name"] for d in ws_docs))
    with col_w2:
        if st.button("✏️ Rename", key=f"ws_ren_btn_{workspace_id}", use_container_width=True):
            st.session_state[f"edit_ws_{workspace_id}"] = not st.session_state.get(f"edit_ws_{workspace_id}", False)
            st.rerun()
    with col_w3:
        if st.button("➕ New PDF Chat", key="new_pdf_ws_btn", use_container_width=True):
            create_new_pdf_workspace()
            st.rerun()

    if st.session_state.get(f"edit_ws_{workspace_id}", False):
        with st.form(key=f"ws_ren_form_{workspace_id}"):
            new_ws_name = st.text_input("Workspace Name", value=ws_title)
            if st.form_submit_button("Save Name", use_container_width=True):
                if new_ws_name.strip():
                    db_manager.update_pdf_workspace_title(user_id, workspace_id, new_ws_name.strip())
                st.session_state[f"edit_ws_{workspace_id}"] = False
                st.rerun()

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploads"
    )

    if st.button(
        "Process Uploaded PDFs",
        type="primary",
        use_container_width=True
    ):

        if not uploaded_files:
            st.warning("Upload at least one PDF.")
        else:

            try:

                with st.spinner(
                    "Extracting PDF text and creating searchable index..."
                ):

                    pdf_payload = [
                        (f.name, f.getvalue()) for f in uploaded_files
                    ]
                    result = rag_engine.index_pdf_workspace(
                        user_id=user_id,
                        workspace_id=workspace_id,
                        pdf_files=pdf_payload
                    )

                st.session_state.pdf_indexed = True

                if ws_title in ("New PDF Workspace", "ARHA PDF Workspace") and uploaded_files:
                    auto_name = uploaded_files[0].name.rsplit(".", 1)[0][:40]
                    db_manager.update_pdf_workspace_title(user_id, workspace_id, auto_name)

                st.success("PDF processing completed.")
                st.rerun()

            except Exception:
                st.error(
                    "PDF processing failed. Check your embedding API "
                    "configuration and PDF file."
                )
                print(traceback.format_exc())

    st.divider()

    st.subheader("Ask or Discuss Your PDFs")

    # Display persistent PDF conversation history
    pdf_history = chat_engine.get_pdf_chat_history(
        user_id=user_id,
        workspace_id=workspace_id,
        limit=100
    )
    for msg in pdf_history:
        role = msg.get("role", "assistant")
        if role in ("user", "assistant"):
            with st.chat_message(role):
                st.markdown(msg.get("message", ""))
                cites = msg.get("metadata", {}).get("citations", [])
                if cites:
                    st.caption("Sources: " + " | ".join(c.get("label", "") for c in cites))

    question = st.text_area(
        "Ask a question about your uploaded documents",
        placeholder=(
            "Example: Explain the main concepts in this PDF."
        ),
        key="pdf_question"
    )

    if st.button("Ask ARHA about PDF", use_container_width=True):

        if not question.strip():
            st.warning("Enter a question first.")

        else:

            try:

                with st.spinner("Searching your PDF workspace..."):

                    prepared = chat_engine.prepare_pdf_chat_question(
                        user_id=user_id,
                        workspace_id=workspace_id,
                        question=question
                    )

                with st.chat_message("assistant"):

                    st.write_stream(
                        chat_engine.stream_pdf_chat_answer(
                            user_id=user_id,
                            workspace_id=workspace_id,
                            prepared_question=prepared
                        )
                    )
                st.rerun()

            except Exception:
                st.error(
                    "Could not answer the PDF question. "
                    "Make sure your documents have been processed."
                )
                print(traceback.format_exc())

    st.divider()

    st.subheader("Compare Documents and Detect Conflicts")

    st.caption(
        "Upload multiple PDFs into the same workspace, then ask ARHA "
        "to compare their claims and identify inconsistent information."
    )

    comparison = st.text_area(
        "What should ARHA compare?",
        placeholder=(
            "Compare the definitions, dates, facts and conclusions "
            "across the uploaded documents. Identify contradictions "
            "and cite the relevant pages."
        ),
        key="pdf_comparison"
    )

    if st.button(
        "Compare Documents",
        use_container_width=True
    ):

        if not comparison.strip():
            st.warning("Enter comparison instructions.")
        else:

            try:

                prepared = chat_engine.prepare_pdf_chat_question(
                    user_id=user_id,
                    workspace_id=workspace_id,
                    question=comparison
                )

                with st.chat_message("assistant"):

                    st.write_stream(
                        chat_engine.stream_pdf_chat_answer(
                            user_id=user_id,
                            workspace_id=workspace_id,
                            prepared_question=prepared
                        )
                    )
                st.rerun()

            except Exception:
                st.error(
                    "Document comparison failed. "
                    "Check that the PDFs have been indexed."
                )
                print(traceback.format_exc())
# =========================================================
# 8. STUDY TOOLS
# =========================================================

def show_study_tools():
    import base64
    import io
    import study_tools, mindmap_engine, voice_engine, council_judge
    from streamlit_mermaid import st_mermaid

    user_id = get_current_user_id()

    st.title("◎ Study Tools")

    st.caption(
        "Learn concepts, generate MCQs, visual mind maps, slide lectures, and AI debates."
    )

    mode = st.selectbox(
        "Choose a study tool",
        [
            "Explain a Topic",
            "Generate MCQs",
            "Generate Practice Questions",
            "Visual Mind Map",
            "Slide + Voice Explainer",
            "AI Debate (Proposer vs Critic)"
        ]
    )

    topic = st.text_input(
        "Topic or Subject",
        placeholder="Example: Operating System - Deadlock"
    )

    level = st.selectbox(
        "Difficulty",
        ["Beginner", "Intermediate", "Advanced"]
    )

    language = st.selectbox(
        "Explanation Language",
        ["Hinglish", "English", "Hindi"]
    )

    number = st.slider(
        "Number of questions",
        min_value=3,
        max_value=20,
        value=5
    )

    if st.button(
        "Generate",
        type="primary",
        use_container_width=True
    ):

        if not topic.strip():
            st.warning("Enter a topic first.")
            return

        try:

            with st.spinner("Preparing your study material..."):

                diff_map = {
                    "Beginner": "easy",
                    "Intermediate": "medium",
                    "Advanced": "hard"
                }

                if mode == "Explain a Topic":
                    result = study_tools.explain_topic(
                        topic=topic,
                        level=level.lower()
                    )
                    st.markdown(result)
                    db_manager.save_study_history_item(user_id, mode, topic, level, "markdown", result)

                elif mode == "Generate MCQs":
                    result = study_tools.generate_mcqs(
                        subject=topic,
                        topic=topic,
                        num_questions=number,
                        difficulty=diff_map[level],
                        include_answer_key=True
                    )
                    ans_map = {a["id"]: a for a in result.get("answer_key", [])}
                    for q in result.get("questions", []):
                        with st.container(border=True):
                            st.markdown(f"**Q{q['id']}. {q['question']}**")
                            for opt_k, opt_v in q.get("options", {}).items():
                                st.write(f"**{opt_k})** {opt_v}")
                            ans = ans_map.get(q["id"])
                            if ans:
                                with st.expander("👁️ Show Answer & Explanation"):
                                    st.success(f"**Correct Answer:** {ans['correct_answer']}")
                                    st.write(ans["explanation"])

                    db_manager.save_study_history_item(user_id, mode, topic, level, "mcqs", result)

                elif mode == "Generate Practice Questions":
                    result = study_tools.generate_subject_questions(
                        subject=topic,
                        topic=topic,
                        num_questions=number,
                        difficulty=diff_map[level]
                    )
                    for q in result:
                        with st.container(border=True):
                            st.markdown(f"**Q{q['id']} ({q.get('question_type', '').title()}):** {q['question']}")

                    db_manager.save_study_history_item(user_id, mode, topic, level, "practice", result)

                elif mode == "Visual Mind Map":
                    mermaid_code = mindmap_engine.generate_mermaid_mindmap(topic)
                    st_mermaid(mermaid_code, height="450px")
                    st.download_button(
                        "Download Mermaid Code",
                        mermaid_code,
                        file_name=f"{topic}_mindmap.mmd"
                    )
                    db_manager.save_study_history_item(user_id, mode, topic, level, "mindmap", mermaid_code)

                elif mode == "Slide + Voice Explainer":
                    slides = mindmap_engine.generate_visual_slides(
                        topic,
                        language=language
                    )
                    for s in slides:
                        with st.container(border=True):
                            title_txt = s.get("title", "")
                            bullets = s.get("bullet_points", [])
                            st.subheader(f"Slide {s.get('slide_number', '')}: {title_txt}")
                            for bp in bullets:
                                st.write(f"• {bp}")
                            if s.get("diagram_ascii"):
                                st.code(s["diagram_ascii"])

                            speech_text = (
                                s.get("narration")
                                or s.get("speaker_notes")
                                or f"{title_txt}. " + ". ".join(bullets)
                            )
                            tts_out = voice_engine.text_to_speech(
                                speech_text,
                                lang="hi" if language in ("Hindi", "Hinglish") else "en"
                            )
                            if isinstance(tts_out, tuple):
                                audio_bytes, audio_fmt = tts_out
                            else:
                                audio_bytes, audio_fmt = tts_out, "audio/mp3"

                            b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
                            st.markdown(
                                f'<audio controls style="width:100%; margin-top:8px;">'
                                f'<source src="data:{audio_fmt};base64,{b64_audio}" type="{audio_fmt}">'
                                f'</audio>',
                                unsafe_allow_html=True
                            )

                    db_manager.save_study_history_item(user_id, mode, topic, level, "slides", {"slides": slides, "lang": language})

                elif mode == "AI Debate (Proposer vs Critic)":
                    debate = council_judge.run_agent_debate(
                        topic,
                        language=language
                    )
                    st.success(f"⚖️ **Final Verdict:**\n\n{debate['verdict']}")
                    col_d1, col_d2 = st.columns(2)
                    with col_d1:
                        st.info(f"👍 **Proposer (GPT-OSS):**\n\n{debate['proposer']}")
                    with col_d2:
                        st.warning(f"🧐 **Critic (Gemini):**\n\n{debate['critic']}")

                    db_manager.save_study_history_item(user_id, mode, topic, level, "debate", debate)

        except Exception as exc:
            st.error(f"Study tool error: {exc}")
            print(traceback.format_exc())

    # Display Permanent Database Study Tools History
    saved_history = db_manager.get_study_history(user_id, limit=25)
    if saved_history:
        st.divider()
        col_h1, col_h2 = st.columns([5, 1])
        with col_h1:
            st.subheader("📚 Saved Study Tools History")
        with col_h2:
            if st.button("Clear History", key="clear_study_hist", use_container_width=True):
                db_manager.clear_study_history(user_id)
                st.rerun()

        for idx, item in enumerate(saved_history, start=1):
            with st.expander(f"{idx}. [{item['mode']}] {item['topic']} ({item['level']})"):
                itype = item["item_type"]
                idata = item["data"]
                if itype == "markdown":
                    st.markdown(idata)
                elif itype == "mindmap":
                    st.code(idata)
                elif itype == "debate":
                    st.success(idata.get("verdict", ""))
                elif itype == "slides":
                    for s in idata.get("slides", []):
                        st.markdown(f"**Slide {s.get('slide_number')}: {s.get('title')}**")
                        for bp in s.get("bullet_points", []):
                            st.write(f"• {bp}")
                elif itype == "mcqs":
                    for q in idata.get("questions", []):
                        st.write(f"**Q{q['id']}.** {q['question']}")
                elif itype == "practice":
                    for q in idata:
                        st.write(f"**Q{q['id']}.** {q['question']}")
# =========================================================
# 9. STUDENT MANAGEMENT
# =========================================================

def show_student_management():

    require_permission("Student Management")

    st.title("♙ Student Management")

    st.caption(
        "Manage student records and review their evaluation history."
    )

    user_id = get_current_user_id()

    add_tab, records_tab = st.tabs([
        "Add Student",
        "Student Records"
    ])

    with add_tab:

        with st.form("add_student_form"):

            name = st.text_input("Student Name")
            roll = st.text_input("Roll Number")
            class_name = st.text_input("Class / Section")

            submitted = st.form_submit_button(
                "Add Student",
                use_container_width=True
            )

        if submitted:

            if not name.strip():
                st.error("Student name is required.")
            else:

                try:

                    result = db_manager.add_student(
                        teacher_user_id=user_id,
                        name=name.strip(),
                        roll_number=roll.strip() or None,
                        class_name=class_name.strip() or None
                    )

                    st.success("Student added successfully.")
                    st.rerun()

                except Exception:
                    st.error("Could not add student.")
                    print(traceback.format_exc())

    with records_tab:

        try:

            students = db_manager.list_students(
                teacher_user_id=user_id,
                include_archived=False
            )

        except Exception:
            st.error("Could not load student records.")
            print(traceback.format_exc())
            return

        if not students:
            st.info("No students have been added yet.")
            return

        student_options = {
            (
                f"{student.get('name', 'Student')} "
                f"({student.get('roll_number') or 'No Roll Number'})"
            ): student["id"]
            for student in students
        }

        selected_label = st.selectbox(
            "Select Student",
            list(student_options.keys())
        )

        student_id = student_options[selected_label]

        col1, col2 = st.columns(2)

        with col1:

            if st.button(
                "View Grading History",
                use_container_width=True
            ):

                try:

                    records = db_manager.get_student_grading_records(
                        teacher_user_id=user_id,
                        student_id=student_id,
                        limit=200
                    )

                    if records:
                        st.session_state["selected_student_records"] = records
                    else:
                        st.session_state["selected_student_records"] = []

                except Exception:
                    st.error("Could not load grading history.")
                    print(traceback.format_exc())

        with col2:

            if st.button(
                "Archive Student",
                use_container_width=True
            ):

                try:

                    db_manager.archive_student(
                        teacher_user_id=user_id,
                        student_id=student_id
                    )

                    st.success("Student archived.")
                    st.rerun()

                except Exception:
                    st.error("Could not archive student.")
                    print(traceback.format_exc())

        records = st.session_state.get(
            "selected_student_records"
        )

        if records is not None:

            st.subheader("Grading History")

            if not records:
                st.info("No grading records found.")
            else:
                st.dataframe(
                    records,
                    use_container_width=True,
                    hide_index=True
                )


# =========================================================
# 10. COPY CHECKER
# =========================================================

def show_copy_checker():
    import exam_grader

    require_permission("Copy Checker")

    st.title("✓ Answer Sheet Copy Checker")
    st.caption(
        "Supports MCQ, Fill in the Blanks, Theory, Numericals & Multi-Page Answers — No JSON needed!"
    )

    user_id = get_current_user_id()

    try:
        students = db_manager.list_students(
            teacher_user_id=user_id,
            include_archived=False
        )
    except Exception:
        st.error("Could not load student records.")
        return

    if not students:
        st.warning("Add a student in Student Management before grading.")
        return

    student_options = {
        f"{s.get('name', 'Student')} ({s.get('roll_number') or 'No Roll Number'})": s["id"]
        for s in students
    }

    if "cc_questions" not in st.session_state:
        st.session_state.cc_questions = [
            {
                "question_id": "Q1",
                "question_text": "Explain the concept of operating system.",
                "max_marks": 5.0,
                "expected_answer": "An operating system manages hardware and software resources.",
                "marking_rubric": "Theory: Definition 1m, functions 2m, explanation 2m"
            }
        ]

    with st.expander("📄 Auto-Extract Questions from Question Paper (PDF / Image)", expanded=False):
        qp_upload = st.file_uploader(
            "Upload Question Paper (Optional)",
            type=["pdf", "png", "jpg", "jpeg", "webp"],
            key="qp_auto_file"
        )
        if st.button("✨ Extract Questions Automatically", use_container_width=True):
            if not qp_upload:
                st.warning("Please upload a Question Paper first.")
            else:
                try:
                    with st.spinner("Reading Question Paper..."):
                        st.session_state.cc_questions = exam_grader.extract_questions_from_paper(
                            qp_upload.getvalue(),
                            qp_upload.name.lower().split(".")[-1]
                        )
                    st.success("Questions extracted! You can edit them below.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")

    st.markdown("### 1. Question Paper & Marking Scheme")
    st.caption("Click '+' at the bottom of the table to add more questions, or double-click any cell to edit.")

    edited_questions = st.data_editor(
        st.session_state.cc_questions,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "question_id": st.column_config.TextColumn("Q. ID", width="small", required=True),
            "question_text": st.column_config.TextColumn("Question (MCQ / Fill-in-blank / Theory / Math)", width="large", required=True),
            "max_marks": st.column_config.NumberColumn("Max Marks", min_value=0.5, max_value=100.0, step=0.5, default=5.0, required=True),
            "expected_answer": st.column_config.TextColumn("Expected Answer / Key", width="medium"),
            "marking_rubric": st.column_config.TextColumn("Type & Rubric", width="medium"),
        },
        key="cc_table_editor"
    )

    st.divider()
    st.markdown("### 2. Upload Student Answer Sheet")

    with st.form("copy_checker_form"):

        student_label = st.selectbox("Select Student", list(student_options.keys()))
        subject = st.text_input("Subject / Paper Name")

        uploaded_file = st.file_uploader(
            "Upload Answer Sheet (Photo or Multi-Page PDF)",
            type=["pdf", "png", "jpg", "jpeg", "webp"]
        )

        teacher_instructions = st.text_area(
            "Teacher Instructions",
            placeholder="e.g., Strict checking for MCQs and Fill in the blanks..."
        )

        teacher_notes = st.text_area(
            "Private Teacher Notes",
            placeholder="Optional notes..."
        )

        step_marking = st.checkbox("Enable step marking (for Math & Theory)", value=True)

        submitted = st.form_submit_button(
            "Evaluate Answer Sheet",
            type="primary",
            use_container_width=True
        )

    if submitted:
        if not uploaded_file:
            st.error("Please upload an answer sheet.")
            return
        if not subject.strip():
            st.error("Please enter the subject.")
            return
        if not edited_questions:
            st.error("Please add at least one question in the table.")
            return

        try:
            with st.spinner("Evaluating answer sheet across all pages..."):
                result = exam_grader.grade_and_save_submission(
                    uploaded_file.getvalue(),
                    uploaded_file.name.lower().split(".")[-1],
                    edited_questions,
                    teacher_user_id=user_id,
                    student_id=student_options[student_label],
                    subject=subject.strip(),
                    file_name=uploaded_file.name,
                    step_marking=step_marking,
                    teacher_instructions=teacher_instructions,
                    teacher_notes=teacher_notes
                )

            st.success("Evaluation completed and saved.")
            st.subheader("Evaluation Result")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Marks Obtained", result.get("total_awarded", "—"))
            with col2:
                st.metric("Maximum Marks", result.get("total_maximum", "—"))
            with col3:
                st.metric("Percentage", f"{result.get('percentage', 0)}%")

            if result.get("overall_feedback"):
                st.info(result["overall_feedback"])

            for q in result.get("questions", []):
                with st.expander(f"{q['question_id']} — {q['awarded_marks']} / {q['max_marks']} Marks", expanded=True):
                    st.write(f"**Question:** {q['question_text']}")
                    st.write(f"**Feedback:** {q['feedback']}")
                    if q.get("step_breakdown"):
                        st.table(q["step_breakdown"])

        except Exception as exc:
            st.error(f"Evaluation failed: {exc}")
            print(traceback.format_exc())


# =========================================================
# 11. DASHBOARD
# =========================================================

def show_dashboard(user):

    st.title("Your Workspace")

    st.caption(
        f"Welcome, {user.get('username', 'User')}."
    )

    if is_demo(user):
        st.info(
            "Recruiter Demo Mode · Your data is isolated "
            "from real user and teacher accounts."
        )

    cards = [
        ("✦ AI Chat", "Your personal AI assistant.", "AI Chat"),
        ("▤ PDF Studio", "Upload and discuss documents.", "PDF Studio"),
        ("◎ Study Tools", "Learn and practice concepts.", "Study Tools"),
        ("◷ Conversations", "Access saved conversations.", "Conversations"),
    ]

    if is_teacher_or_demo(user):
        cards.extend([
            ("✓ Copy Checker", "Evaluate answer sheets.", "Copy Checker"),
            ("♙ Student Management", "Manage academic records.", "Student Management"),
        ])

    for start in range(0, len(cards), 2):

        columns = st.columns(2)

        for column, item in zip(columns, cards[start:start + 2]):

            title, description, page = item

            with column:

                st.markdown(
                    f"""
                    <div class="arha-card">
                        <h3>{title}</h3>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if st.button(
                    f"Open {page}",
                    key=f"dashboard_{page}",
                    use_container_width=True
                ):

                    st.session_state.active_page = page

                    if page != "AI Chat":
                        st.session_state.chat_session_id = None

                    st.rerun()

# =========================================================
# 13. SIDEBAR
# =========================================================

def show_sidebar(user):

    user_id = int(user["id"])

    with st.sidebar:

        st.markdown(
            "<div class='arha-brand'>✦ ARHA</div>",
            unsafe_allow_html=True
        )

        st.caption("Personal AI Workspace")

        if is_demo(user):
            st.warning("Recruiter Demo")

        st.divider()

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("+ New Chat", use_container_width=True):
                create_new_chat()
                st.rerun()
        with col_btn2:
            if st.button("+ New PDF", use_container_width=True):
                create_new_pdf_workspace()
                st.rerun()

        pages = [
            "Dashboard",
            "AI Chat",
            "PDF Studio",
            "Study Tools",
            "Conversations",
        ]

        if is_teacher_or_demo(user):
            pages.extend([
                "Copy Checker",
                "Student Management"
            ])

        st.markdown("### Workspace")

        for page in pages:

            if st.button(
                page,
                key=f"nav_{page}",
                use_container_width=True
            ):

                if not can_access_page(user, page):
                    st.error("Access denied.")
                else:
                    st.session_state.active_page = page

                    if page != "AI Chat":
                        st.session_state.chat_session_id = None

                    if page == "PDF Studio":
                        st.session_state.pdf_workspace_id = None

                    st.rerun()

        st.divider()

        st.markdown("### Recent Conversations")

        sessions = db_manager.get_user_sessions(
            user_id=user_id,
            limit=15
        )

        if not sessions:
            st.caption("No conversations yet.")

        else:

            for session in sessions:

                session_id = str(session["session_id"])
                title = session.get("title") or "New Conversation"

                if len(title) > 23:
                    title = title[:23] + "..."

                if st.button(
                    f"💬 {title}",
                    key=f"history_{session_id}",
                    use_container_width=True
                ):
                    load_chat(session_id)
                    st.rerun()

        st.divider()

        st.markdown("### Recent PDF Chats")

        pdf_workspaces = db_manager.list_pdf_workspaces(
            user_id=user_id,
            limit=15
        )

        if not pdf_workspaces:
            st.caption("No PDF workspaces yet.")

        else:

            for ws in pdf_workspaces:

                ws_id = ws["id"]
                ws_title = ws.get("title") or "PDF Workspace"

                if len(ws_title) > 23:
                    ws_title = ws_title[:23] + "..."

                if st.button(
                    f"📄 {ws_title}",
                    key=f"side_ws_{ws_id}",
                    use_container_width=True
                ):
                    load_pdf_workspace(ws_id)
                    st.rerun()

        st.divider()

        st.caption("SIGNED IN AS")
        st.write(user.get("username", "User"))
        st.caption(user.get("email", ""))

        if st.button("Settings", use_container_width=True):
            st.session_state.active_page = "Settings"
            st.rerun()

        if st.button("Logout", use_container_width=True):

            auth_manager.logout_user()

            st.session_state.user = None
            st.session_state.chat_session_id = None
            st.session_state.pdf_workspace_id = None
            st.session_state.pdf_workspace_owner = None
            st.session_state.pdf_indexed = False
            st.session_state.active_page = "Dashboard"

            st.rerun()

# =========================================================
# 12. SETTINGS
# =========================================================

def show_settings(user):

    st.title("Settings")

    st.subheader("Appearance")

    selected = st.radio(
        "Choose theme",
        ["dark", "light"],
        index=0 if st.session_state.theme == "dark" else 1,
        format_func=lambda value: (
            "Dark" if value == "dark" else "Light"
        ),
        horizontal=True
    )

    if selected != st.session_state.theme:
        st.session_state.theme = selected
        st.rerun()

    st.divider()

    st.subheader("Account")

    st.write("Username:", user.get("username"))
    st.write("Email:", user.get("email"))
    st.write("Account Type:", get_role(user).title())


# =========================================================

# =========================================================
# 14. MAIN ROUTER
# =========================================================

def main():

    user = st.session_state.user

    if not user:
        show_auth_screen()
        return

    # Always refresh role and account details from database.
    fresh_user = auth_manager.get_user(int(user["id"]))

    if not fresh_user:
        st.session_state.user = None
        reset_user_workspace()
        st.rerun()

    st.session_state.user = fresh_user
    user = fresh_user

    allowed_pages = [
        "Dashboard",
        "AI Chat",
        "PDF Studio",
        "Study Tools",
        "Conversations",
        "Settings",
    ]

    if is_teacher_or_demo(user):
        allowed_pages.extend([
            "Copy Checker",
            "Student Management"
        ])

    if st.session_state.active_page not in allowed_pages:
        st.session_state.active_page = "Dashboard"

    show_sidebar(user)

    page = st.session_state.active_page

    if page == "Dashboard":
        show_dashboard(user)

    elif page == "AI Chat":
        show_ai_chat()

    elif page == "PDF Studio":
        show_pdf_studio()

    elif page == "Study Tools":
        show_study_tools()

    elif page == "Conversations":
        show_conversations()

    elif page == "Settings":
        show_settings(user)

    elif page == "Copy Checker":
        show_copy_checker()

    elif page == "Student Management":
        show_student_management()

    else:
        st.session_state.active_page = "Dashboard"
        st.rerun()


# =========================================================
# 15. START APPLICATION
# =========================================================

if __name__ == "__main__":
    main()
