# memory/memory_integration.py

import asyncio
import sys
import os

# Ensure python finds the module path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.messages import HumanMessage
from memory.chat_manager import chat_manager
from memory.chat_memory import app as memory_app, chat_service


class ChatIntegrationService:

    async def create_new_chat(self, user_id: str, title: str = "New Conversation"):
        return chat_manager.create_session(user_id, title)

    async def send_message(self, user_id: str, session_id: str, text: str):
        """
        Main pipeline:
        DB Load -> LangGraph (Augment -> Respond) -> DB Save
        """
        # 1. Verify session
        session = chat_manager.get_session(session_id, user_id)
        if not session:
            return {"error": "Session not found"}

        # 2. Load Context
        # We load the last 4 messages to give the Augmenter context of what happened previously.
        context_data = chat_manager.get_recent_messages(session_id, limit=4)

        # Prepare input for LangGraph
        # We combine loaded DB history + New Incoming Message
        current_messages = context_data["messages"]
        current_messages.append(HumanMessage(content=text))

        initial_state = {
            "messages": current_messages,
            "summary": context_data.get("summary", "")
        }

        # 3. Run LangGraph
        # The graph will now: Augment Query -> Generate Response
        config = {"configurable": {"thread_id": session_id}}

        # We use 'invoke' or 'ainvoke' on the compiled graph
        output_state = await memory_app.ainvoke(initial_state, config)

        # 4. Extract Results
        # The last message in output_state is the AI response
        ai_response_content = output_state["messages"][-1].content

        # Note: We do NOT look at output_state["messages"][-2] for saving to DB,
        # because that contains the REWRITTEN user query. We want to save the ORIGINAL 'text'.

        # 5. Summary Logic (Periodic)
        current_summary = context_data.get("summary", "")
        total_messages = chat_manager.get_message_count(session_id)
        new_summary = None

        # Check if we need to summarize (e.g., every 6 messages after first 10)
        if total_messages >= 10 and total_messages % 6 == 0:
            print(f"📝 Updating summary...")
            # Load a larger chunk of history for summarization
            summ_context = chat_manager.get_recent_messages(session_id, limit=10)
            new_summary = await chat_service.create_summary(summ_context["messages"], current_summary)

        # 6. Save Interaction to MongoDB
        # Persist the ORIGINAL user text and the AI response
        chat_manager.save_interaction(
            session_id=session_id,
            user_msg=text,  # <--- Saving original input
            ai_msg=ai_response_content,
            new_summary=new_summary if new_summary else None
        )

        return {
            "session_id": session_id,
            "original_query": text,
            # Optional: return augmented query if you want to show "I understood this as..."
            # "interpreted_query": output_state["messages"][-2].content,
            "ai_response": ai_response_content,
            "total_messages": total_messages + 2
        }


# ... (Rest of the main/test function remains the same as your original code)
async def main():
    service = ChatIntegrationService()
    user_id = "user_123"

    # Cleanup previous test run (optional)
    # chat_manager.collection.delete_many({"user_id": user_id})

    session_id = await service.create_new_chat(user_id, "Augmentation Test")
    print(f"Session: {session_id}")

    questions = [
        "What is photosynthesis?",
        "Why is it important?",  # Should rewrite to "Why is photosynthesis important?"
        "Where does it happen?"  # Should rewrite to "Where does photosynthesis happen?"
    ]

    for q in questions:
        print(f"\nUser: {q}")
        res = await service.send_message(user_id, session_id, q)
        print(f"AI: {res['ai_response']}")


if __name__ == "__main__":
    asyncio.run(main())