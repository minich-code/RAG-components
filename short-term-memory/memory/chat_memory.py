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