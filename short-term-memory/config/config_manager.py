# config/config_manager.py
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# --- MongoDB Configuration ---
MONGODB_URI = os.getenv("MONGODB_URI")
if not MONGODB_URI:
    raise ValueError("MONGODB_URI environment variable not set.")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "RAG_chats")

# --- Groq API Configuration ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY environment variable not set.")