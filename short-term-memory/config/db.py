

# config/db.py
from langgraph.checkpoint.mongodb import MongoDBSaver
from config.config_manager import MONGODB_URI

saver = MongoDBSaver.from_conn_string(conn_string=MONGODB_URI)