
# frontend/app.py

import streamlit as st
import asyncio
import sys
import os

# --- PATH SETUP ---
# We need to add the root directory to sys.path so we can import from 'memory'
# This assumes your folder structure is: root/frontend/app.py and root/memory/...
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, '..'))
sys.path.append(root_dir)

# --- IMPORTS ---
from memory.memory_integration import ChatIntegrationService
from memory.chat_manager import chat_manager

# --- CONFIGURATION ---
st.set_page_config(page_title="LangGraph Memory Chat", layout="wide")

# Hardcoded user for this demo
USER_ID = "user_123"

# --- STATE MANAGEMENT ---
# Initialize the integration service
if "chat_service" not in st.session_state:
    st.session_state.chat_service = ChatIntegrationService()

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

# --- HELPER FUNCTIONS ---

def get_user_sessions():
    """Helper to fetch all sessions for the sidebar list directly from Mongo."""
    # We use the existing chat_manager instance to query
    cursor = chat_manager.collection.find(
        {"user_id": USER_ID},
        {"session_id": 1, "title": 1, "created_at": 1}
    ).sort("updated_at", -1)
    return list(cursor)

async def create_new_chat():
    """Async wrapper to create a new chat."""
    session_id = await st.session_state.chat_service.create_new_chat(USER_ID, "New Conversation")
    return session_id

async def send_msg(session_id, text):
    """Async wrapper to send message."""
    return await st.session_state.chat_service.send_message(USER_ID, session_id, text)

# --- SIDEBAR (Session Management) ---
with st.sidebar:
    st.title("🗂️ Chat History")

    # Button to create new chat
    if st.button("➕ New Chat", use_container_width=True):
        new_id = asyncio.run(create_new_chat())
        st.session_state.current_session_id = new_id
        st.rerun()

    st.divider()

    # List existing sessions
    sessions = get_user_sessions()

    if not sessions:
        st.info("No chat history found.")

    for s in sessions:
        # Create two columns: Big one for the chat name, small one for delete
        col1, col2 = st.columns([0.8, 0.2])

        label = s.get("title", "Untitled Chat")

        # Column 1: The Chat Selection Button
        with col1:
            if st.button(f"💬 {label}", key=f"btn_{s['session_id']}", use_container_width=True):
                st.session_state.current_session_id = s["session_id"]
                st.rerun()

        # Column 2: The Delete Button
        with col2:
            if st.button("🗑️", key=f"del_{s['session_id']}", help="Delete this chat"):
                # 1. Call the delete method directly
                chat_manager.delete_session(s['session_id'])

                # 2. If we deleted the active chat, reset the view
                if st.session_state.current_session_id == s['session_id']:
                    st.session_state.current_session_id = None

                # 3. Rerun to refresh the list
                st.rerun()

# --- MAIN CHAT AREA ---

if not st.session_state.current_session_id:
    # Welcome Screen
    st.title("🧠 LangGraph Memory Agent")
    st.markdown("""
    Welcome! This AI remembers context from your conversation.

    **Features:**
    - 🔄 **LangGraph Reasoning:** Rewrites your queries based on context.
    - 💾 **MongoDB Storage:** Persists your history.
    - 📝 **Auto-Summarization:** Compresses long chats into a rolling summary.

    *Select a chat from the sidebar or click "New Chat" to begin.*
    """)

else:
    # Load the active session data from MongoDB
    session_data = chat_manager.get_session(st.session_state.current_session_id, USER_ID)

    if session_data:
        current_summary = session_data.get("summary", "No summary yet.")
        history = session_data.get("full_history", [])

        # 1. Header
        st.subheader(f"Chat Session: {session_data.get('title', 'Untitled')}")

        # 2. "Brain View" (The Summary)
        with st.expander("🧠 View AI Memory (Current Summary)", expanded=False):
            st.info(f"**Context:** {current_summary}")
            st.caption(f"Session ID: {st.session_state.current_session_id}")

        # 3. Display Chat History
        # We iterate through the full history from MongoDB
        for msg in history:
            role = "user" if msg["type"] == "human" else "assistant"
            avatar = "👤" if role == "user" else "🤖"

            with st.chat_message(role, avatar=avatar):
                st.markdown(msg["content"])

        # 4. Input Handling
        if prompt := st.chat_input("Ask a question..."):

            # A. Show user message immediately
            with st.chat_message("user", avatar="👤"):
                st.markdown(prompt)

            # B. Show a spinner while backend processes
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking & checking memory..."):
                    # Run the async backend call
                    response_data = asyncio.run(send_msg(st.session_state.current_session_id, prompt))

                # C. Display AI Response
                st.markdown(response_data["ai_response"])

                # Optional: Show what the Augmenter did
                # This is great for demos to show the "Reasoning"
                # if "original_query" in response_data:
                #     st.caption(f"🕵️ (Internal Query: '{response_data['interpreted_query']}')")

            # D. Rerun to update the Summary expander at the top
            st.rerun()

    else:
        st.error("Session not found in database.")