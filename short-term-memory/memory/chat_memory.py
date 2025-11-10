

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# memory/chat_memory.py
import os
import sys
import json
from typing import Dict, Any, Annotated, List, Optional
from langgraph.graph import MessagesState, StateGraph, START, END
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    BaseMessage,
    SystemMessage
)
from langchain_groq import ChatGroq
from langgraph.graph.message import add_messages
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Get API key directly from environment
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable not set.")

# Use simple in-memory checkpointer for testing
from langgraph.checkpoint.memory import MemorySaver

checkpointer = MemorySaver()


# ==============================================================================
# STATE DEFINITION (rest of your code remains the same)
# ==============================================================================
class GraphState(MessagesState):
    messages: Annotated[list[BaseMessage], add_messages]
    memory_window_size: int = 6
    user_name: Optional[str] = None
    summary: Optional[str] = None
    conversation_start_time: Optional[str] = None


# ==============================================================================
# RESPONSE GENERATOR SERVICE (rest of your code remains the same)
# ==============================================================================
class SimpleResponseGenerator:
    def __init__(self):
        # Main response LLM with 50-token limit
        self.llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=GROQ_API_KEY,
            temperature=0.1,
            max_tokens=50
        )

        # Helper LLM for summarization and entity extraction
        self.helper_llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=GROQ_API_KEY,
            temperature=0.0,
            max_tokens=150
        )

    def _build_prompt_with_history(self, messages: list[BaseMessage], state: GraphState) -> list[BaseMessage]:
        system_content = "You are a helpful, friendly, and concise AI assistant."

        if state.get("user_name"):
            system_content += f" You are speaking with {state['user_name']}."

        if state.get("summary"):
            summary_context = (
                f"\n\nHere is a summary of the older parts of your conversation: {state['summary']}"
            )
            system_content += summary_context

        system_prompt = SystemMessage(content=system_content)
        return [system_prompt] + messages

    def generate_response(self, messages: list[BaseMessage], state: GraphState) -> str:
        prompt = self._build_prompt_with_history(messages, state)
        response = self.llm.invoke(prompt)
        return response.content

    def extract_entities_llm(self, text: str) -> Dict[str, Any]:
        prompt = f"""
        Extract key entities from this text. Return ONLY valid JSON.

        Text: "{text}"

        Look for:
        - name: if a person's name is mentioned
        - preferences: interests, likes, favorites
        - topics: discussed subjects
        - other relevant information

        Return JSON format: {{"name": "...", "preferences": ["..."], "topics": ["..."], "other_info": "..."}}
        If no entities found, return {{}}.
        """

        try:
            response = self.helper_llm.invoke([
                SystemMessage(content="You are an entity extraction expert. Return only valid JSON."),
                HumanMessage(content=prompt)
            ])
            entities = json.loads(response.content.strip())
            return entities
        except json.JSONDecodeError:
            print("Failed to parse entity extraction response as JSON")
            return {}
        except Exception as e:
            print(f"Entity extraction error: {e}")
            return {}

    def summarize_conversation(self, messages: list[BaseMessage], existing_summary: str = "") -> str:
        conversation_text = "\n".join([f"{m.type}: {m.content}" for m in messages])

        if existing_summary:
            prompt = f"""
            Update and compress this existing summary with new conversation context.

            Existing Summary: {existing_summary}

            New Conversation to Incorporate:
            {conversation_text}

            Create a concise updated summary (under 100 words) that captures key information from both.
            Focus on maintaining important user preferences, facts, and conversation flow.
            """
        else:
            prompt = f"""
            Summarize this conversation concisely (under 100 words), capturing key facts, user preferences, and main topics.

            Conversation:
            {conversation_text}
            """

        response = self.helper_llm.invoke([
            SystemMessage(content="You are a summarization expert. Create concise, informative summaries."),
            HumanMessage(content=prompt)
        ])
        return response.content.strip()

    def compress_summary(self, summary: str, max_words: int = 75) -> str:
        if len(summary.split()) <= max_words:
            return summary

        prompt = f"""
        Compress this summary to under {max_words} words while preserving key information:

        {summary}

        Focus on keeping: user preferences, important facts, conversation topics.
        """

        response = self.helper_llm.invoke([
            SystemMessage(content="You compress text while preserving meaning."),
            HumanMessage(content=prompt)
        ])
        return response.content.strip()


generator = SimpleResponseGenerator()


# ==============================================================================
# GRAPH NODES (rest of your code remains the same)
# ==============================================================================
def memory_management_node(state: GraphState) -> Dict[str, Any]:
    print("\n--- 🧠 Memory Extraction ---")
    updates = {"memory_window_size": 6}

    if not state.get("conversation_start_time"):
        updates["conversation_start_time"] = datetime.now().isoformat()

    last_message = state['messages'][-1] if state['messages'] else None

    if isinstance(last_message, HumanMessage):
        entities = generator.extract_entities_llm(last_message.content)
        if entities:
            print(f"LLM extracted entities: {entities}")
            if entities.get("name") and not state.get("user_name"):
                updates["user_name"] = entities["name"]
                print(f"Extracted and saved user name: '{entities['name']}'")

    if state.get("user_name"):
        print(f"Known user: {state['user_name']}")

    return updates


def summarization_node(state: GraphState) -> Dict[str, Any]:
    print("\n--- 📝 Summarization ---")
    K = state.get("memory_window_size", 6)
    all_messages = state['messages']

    if len(all_messages) > K:
        messages_to_summarize = all_messages[:-K]
        existing_summary = state.get("summary", "")
        print(f"Summarizing {len(messages_to_summarize)} older messages...")

        try:
            new_summary = generator.summarize_conversation(messages_to_summarize, existing_summary)
            compressed_summary = generator.compress_summary(new_summary)
            print(f"Updated Summary ({len(compressed_summary.split())} words): '{compressed_summary}'")
            return {"summary": compressed_summary}
        except Exception as e:
            print(f"Summarization failed: {e}")
            return {"summary": existing_summary}
    else:
        print("No summarization needed yet.")
        return {}


def llm_node(state: GraphState) -> Dict[str, Any]:
    print("\n--- 🤖 LLM Processing ---")
    K = state.get("memory_window_size", 6)
    recent_messages = state['messages'][-K:]

    if state.get("summary"):
        print("Using [Summary] + rolling window for LLM context")
    else:
        print(f"Using rolling window of last {len(recent_messages)} messages")

    try:
        response_text = generator.generate_response(recent_messages, state)
        print("LLM response generated (max 50 tokens)")
        ai_response = AIMessage(content=response_text)
        return {"messages": [ai_response]}
    except Exception as e:
        error_msg = f"I encountered an error: {str(e)}"
        print(f"LLM error: {e}")
        return {"messages": [AIMessage(content=error_msg)]}


# ==============================================================================
# DEFINE GRAPH WORKFLOW
# ==============================================================================
workflow = StateGraph(GraphState)

workflow.add_node("memory_manager", memory_management_node)
workflow.add_node("summarizer", summarization_node)
workflow.add_node("llm", llm_node)

workflow.add_edge(START, "memory_manager")
workflow.add_edge("memory_manager", "summarizer")
workflow.add_edge("summarizer", "llm")
workflow.add_edge("llm", END)

# Compile the app with checkpointer
app = workflow.compile(checkpointer=checkpointer)


# Print graph structure
print("\n" + "="*50)
print("GRAPH STRUCTURE")
print("="*50)
print(app.get_graph().draw_ascii())


def get_memory_system():
    return {
        'app': app,
        'generator': generator,
        'checkpointer': checkpointer,
        'GraphState': GraphState
    }


# ==============================================================================
# TEST FUNCTION
# ==============================================================================
# ==============================================================================
# TEST FUNCTION
# ==============================================================================
def test_conversation():
    memory_system = get_memory_system()
    app = memory_system['app']
    config = {"configurable": {"thread_id": "test_thread_123"}}

    test_messages = [
        "Hi there!",
        "My name is Alex and I love hiking and reading sci-fi books",
        "What would you recommend for a beginner hiker?",
    ]

    print("\n" + "=" * 50)
    print("STARTING CONVERSATION TEST")
    print("=" * 50)

    for i, message in enumerate(test_messages, 1):
        print(f"\n💬 Turn {i}: User: '{message}'")
        result = app.invoke(
            {"messages": [HumanMessage(content=message)]},
            config=config
        )
        ai_response = result["messages"][-1].content
        print(f"🤖 AI: '{ai_response}'")
        print(f"🧠 Memory State:")
        print(f"  - User Name: {result.get('user_name', 'Not set')}")
        print(f"  - Summary: {result.get('summary', 'No summary yet')}")
        print("-" * 40)

    print("\n✅ Conversation test completed!")


# def visualize_graph():
#     """Generate Mermaid.js diagram of the graph"""
#     memory_system = get_memory_system()
#     app = memory_system['app']
#
#     print("\n" + "=" * 50)
#     print("MERMAID DIAGRAM")
#     print("=" * 50)
#     print("Copy this into https://mermaid.live/ to visualize:")
#     print(app.get_graph().draw_mermaid())
#
#     # Also save to file
#     with open("graph_diagram.mmd", "w") as f:
#         f.write(app.get_graph().draw_mermaid())
#     print("✅ Graph diagram saved as 'graph_diagram.mmd'")


if __name__ == "__main__":
    print("🧪 Testing Chat Memory System...")

    # First visualize the graph
    #visualize_graph()

    # Then run the conversation test
    try:
        test_conversation()
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback

        traceback.print_exc()