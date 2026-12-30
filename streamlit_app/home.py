"""
Home page for Streamlit authentication interface.
"""

from pathlib import Path
from uuid import uuid4

import streamlit as st

from streamlit_app.utils.api_client import LOCAL_MODE, create_user, login_user, get_api_token

st.set_page_config(page_title="Adaptive RAG", page_icon=":material/description:")

if LOCAL_MODE:
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid4())
    st.switch_page("pages/chat.py")

st.html(Path(__file__).resolve().with_name("workspace.css"))
st.html("""
    <div class="masthead">
        <div class="brand"><span class="brand-mark" aria-hidden="true">AR</span> Adaptive RAG</div>
    </div>
    <header class="page-intro">
        <h1>Sign in</h1>
        <p>Open your Adaptive RAG conversation workspace.</p>
    </header>
""")

# Step 1: Fetch API token only once per session
if "session_id" not in st.session_state:
    try:
        token = get_api_token()
    except (OSError, ValueError, KeyError):
        token = None
    if token:
        st.session_state["session_id"] = token
    else:
        st.error("The sign-in service is unavailable.")
        st.stop()

# Step 2: Render login/signup form
with st.form("auth_form"):
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    mode = st.radio("Account action", ["Sign in", "Create account"])
    submit = st.form_submit_button("Continue", type="primary")

# Step 3: Handle login/account creation
if submit:
    if not username or not password:
        st.error("Username and password required.")
    else:
        if mode == "Create account":
            success = create_user(username, password, st.session_state["session_id"])
            if success:
                st.success("User created. Please log in.")
            else:
                st.error("User creation failed.")
        else:
            try:
                response = login_user(username, password, st.session_state["session_id"])
            except (OSError, ValueError, KeyError):
                response = None
            if response and response.get("jwt"):
                st.session_state["jwt_token"] = response["jwt"]
                st.session_state["username"] = username
                st.switch_page("pages/chat.py")
            else:
                st.error("Sign-in failed. Check your credentials and try again.")
