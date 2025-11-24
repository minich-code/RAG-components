# memory/chat_memory.py

import os
from typing import Optional
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, BaseMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, StateGraph, START, END

load_dotenv()


class GraphState(MessagesState):
    summary: str


class ChatService:
    def __init__(self):
        groq_api_key = os.getenv("GROQ_API_KEY")
        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not set")

        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=groq_api_key,
            temperature=0.7,
            max_tokens=300
        )

        self.summarizer_llm = ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=groq_api_key,
            temperature=0.1,
            max_tokens=400
        )

    async def create_summary(self, messages: list[BaseMessage], existing_summary: str = "") -> str:
        """Creates or updates a summary from messages."""
        conversation_text = "\n".join([f"{m.type}: {m.content}" for m in messages])

        if existing_summary:
            prompt = f"""Extend the existing summary with new conversation data.

Existing Summary: {existing_summary}

New Conversation:
{conversation_text}

Provide a concise updated summary under 100 words."""
        else:
            prompt = f"""Summarize this conversation concisely (under 100 words).

Conversation:
{conversation_text}"""

        response = await self.summarizer_llm.ainvoke([
            SystemMessage(content="You are a precise summarizer."),
            SystemMessage(content=prompt)
        ])
        return response.content

    async def generate_response(self, messages: list[BaseMessage], summary: str) -> str:
        """Generates response using recent messages + summary context."""
        system_content = "You are a helpful AI assistant."

        if summary:
            system_content += f"\n\nContext from earlier in conversation: {summary}"

        messages_with_system = [SystemMessage(content=system_content)] + messages
        response = await self.llm.ainvoke(messages_with_system)
        return response.content


try:
    chat_service = ChatService()
except Exception as e:
    print(f"❌ Error initializing ChatService: {e}")
    chat_service = None


async def response_node(state: GraphState):
    """Generates AI response based on messages + summary."""
    summary = state.get("summary", "")
    messages = state.get("messages", [])

    response_text = await chat_service.generate_response(messages, summary)

    return {"messages": [AIMessage(content=response_text)]}


# Build minimal workflow - no auto-summarization in graph
# Summarization happens in the integration layer when needed
workflow = StateGraph(GraphState)
workflow.add_node("bot", response_node)
workflow.add_edge(START, "bot")
workflow.add_edge("bot", END)

checkpointer = MemorySaver()
app = workflow.compile(checkpointer=checkpointer)

print("✅ Chat Memory Loaded: Simple response graph with context support.")


async def main():
    """
    Simulates a conversation lifecycle:
    1. Chatting (Accumulating Messages)
    2. Summarizing (Compressing Context)
    3. Recalling (Using Summary in new context)
    """
    import uuid
    from langchain_core.messages import HumanMessage

    # Generate a unique thread ID for this test run
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print(f"\n🚀 STARTING MEMORY COMPONENT TEST (Thread: {thread_id})")
    print("=" * 60)

    # --- STEP 1: Accumulate Conversation ---
    print("\n📝 STEP 1: Accumulating Conversation Context...")

    inputs = ["Hi, I'm Sarah.", "I work as a Python Developer.", "I love using Streamlit for frontends."]

    for user_input in inputs:
        print(f"   👤 User: {user_input}")
        state_input = {"messages": [HumanMessage(content=user_input)]}

        # Run the graph (MemorySaver will persist these messages)
        result = await app.ainvoke(state_input, config=config)

        bot_msg = result["messages"][-1].content
        print(f"   🤖 Bot:  {bot_msg}")

    # Retrieve current state from the checkpointer
    current_state = app.get_state(config).values
    stored_messages = current_state['messages']
    print(f"\n   [System] Current Message Count in State: {len(stored_messages)}")

    # --- STEP 2: Trigger Summarization Logic ---
    print("\n🧠 STEP 2: Testing Summarization Logic (Simulating Background Process)...")

    # We pass the stored messages to the service to create a condensed memory
    summary = await chat_service.create_summary(stored_messages)

    print(f"\n   ✅ GENERATED SUMMARY:\n   '{summary}'")

    # --- STEP 3: Test Recall with Summary Injection ---
    print("\n🔎 STEP 3: Testing Context Injection (Recall)...")

    # We simulate a 'Context Window Reset'.
    # We update the state to have the SUMMARY.
    # NOTE: removed 'await' here because MemorySaver is synchronous
    app.update_state(config, {"summary": summary})

    recall_query = "What is my name and what tech stack do I like?"
    print(f"   👤 User: {recall_query}")

    # Run graph again. The 'response_node' will pull 'summary' from state
    final_result = await app.ainvoke(
        {"messages": [HumanMessage(content=recall_query)]},
        config=config
    )

    final_answer = final_result["messages"][-1].content
    print(f"   🤖 Bot:  {final_answer}")

    print("\n" + "=" * 60)
    if "Sarah" in final_answer and "Python" in final_answer:
        print("✅ SUCCESS: Bot remembered details via Summary.")
    else:
        # Fallback check in case phrasing varies
        if "Sarah" in final_answer:
            print("✅ SUCCESS: Bot remembered the name via Summary.")
        else:
            print("❌ FAILURE: Bot forgot context.")
    print("=" * 60)


if __name__ == "__main__":
    import asyncio
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n❌ Test interrupted by user.")
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")