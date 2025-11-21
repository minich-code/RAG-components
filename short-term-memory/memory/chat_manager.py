# memory/chat_manager.py

import os
import uuid
from datetime import datetime
from typing import List, Dict, Optional, Any
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING, DESCENDING

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

load_dotenv()

class MongoChatManager:
    def __init__(self):
        mongo_uri = os.getenv("MONGODB_URI")
        db_name = os.getenv("MONGODB_DB_NAME", "chatHistory")

        if not mongo_uri:
            raise ValueError("MONGODB_URI is not set.")

        self.client = MongoClient(mongo_uri)
        self.db = self.client[db_name]
        self.collection = self.db["chat_sessions"]

        self.collection.create_index([("user_id", ASCENDING), ("updated_at", DESCENDING)])
        self.collection.create_index("session_id", unique=True)
        print("✅ Chat Manager: Connected to MongoDB.")

    def _msg_to_dict(self, msg: BaseMessage) -> Dict:
        if isinstance(msg, HumanMessage):
            return {"type": "human", "content": msg.content}
        if isinstance(msg, AIMessage):
            return {"type": "ai", "content": msg.content}
        return {"type": "system", "content": msg.content}

    def _dict_to_msg(self, doc: Dict) -> BaseMessage:
        if doc["type"] == "human":
            return HumanMessage(content=doc["content"])
        if doc["type"] == "ai":
            return AIMessage(content=doc["content"])
        return HumanMessage(content=doc["content"])

    def create_session(self, user_id: str, title: str = "New Conversation") -> str:
        session_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        doc = {
            "session_id": session_id,
            "user_id": user_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
            "summary": "",
            "full_history": []
        }
        self.collection.insert_one(doc)
        return session_id

    def get_recent_messages(self, session_id: str, limit: int = 4) -> Dict[str, Any]:
        """
        Load summary + last 'limit' messages for immediate context.
        Args:
            session_id: The session to load
            limit: Number of individual messages to load (default 4)
        """
        doc = self.collection.find_one({"session_id": session_id})
        if not doc:
            return {"messages": [], "summary": ""}

        full_history = doc.get("full_history", [])
        summary = doc.get("summary", "")

        # Get the last N messages
        recent_dicts = full_history[-limit:] if full_history else []
        messages = [self._dict_to_msg(m) for m in recent_dicts]

        return {
            "messages": messages,
            "summary": summary
        }

    def save_interaction(self, session_id: str, user_msg: str, ai_msg: str, new_summary: str = None):
        """
        Append user message and AI response to MongoDB.
        IMPORTANT: This saves the ORIGINAL user message, not the augmented one.
        """
        user_dict = {"type": "human", "content": user_msg}
        ai_dict = {"type": "ai", "content": ai_msg}

        update_doc = {
            "$push": {
                "full_history": {"$each": [user_dict, ai_dict]}
            },
            "$set": {
                "updated_at": datetime.now().isoformat()
            }
        }

        if new_summary is not None:
            update_doc["$set"]["summary"] = new_summary

        self.collection.update_one({"session_id": session_id}, update_doc)

    def delete_session(self, session_id: str):
        """Deletes a specific session from MongoDB."""
        self.collection.delete_one({"session_id": session_id})
        print(f"🗑️ Deleted session: {session_id}")

    def get_session(self, session_id: str, user_id: str) -> Optional[Dict]:
        return self.collection.find_one({"session_id": session_id, "user_id": user_id})

    def get_message_count(self, session_id: str) -> int:
        doc = self.collection.find_one({"session_id": session_id})
        if not doc: return 0
        return len(doc.get("full_history", []))

chat_manager = MongoChatManager()