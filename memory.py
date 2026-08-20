# memory.py

import json
import os
import sqlite3
from collections import Counter, defaultdict

import chromadb
from sentence_transformers import SentenceTransformer


class MemoryManager:
    def __init__(self, db_path=None, collection_name='long_term_memory'):
        # Conversation history stays on-device. AXIS_DATA_DIR relocates it.
        if db_path is None:
            data_dir = os.getenv("AXIS_DATA_DIR", "data")
            os.makedirs(data_dir, exist_ok=True)
            db_path = os.path.join(data_dir, "conversation_history.db")
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.cursor.execute('CREATE TABLE IF NOT EXISTS history (role TEXT, content TEXT)')
        # PersistentClient, not Client(): the in-memory client silently drops all
        # long-term memory on restart, which contradicts the whole point of the
        # on-device memory tier.
        chroma_dir = os.path.join(os.path.dirname(db_path) or ".", "chroma")
        self.chroma_client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = self.chroma_client.get_or_create_collection(name=collection_name)

        # Prefer the fine-tuned retriever if it has been downloaded; otherwise
        # fall back to the public base model so a fresh clone still runs.
        retriever_path = os.getenv("AXIS_RETRIEVER_MODEL", "axis-retriever-model")
        try:
            if not os.path.isdir(retriever_path):
                raise FileNotFoundError(retriever_path)
            self.embedding_model = SentenceTransformer(retriever_path)
            print("Fine-tuned retriever model loaded successfully.")
        except Exception:
            print(f"WARNING: retriever model '{retriever_path}' not found. "
                  "Falling back to `all-MiniLM-L6-v2`.")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')


        self.memory_id_counter = self.collection.count()
        self.cursor.execute('CREATE TABLE IF NOT EXISTS action_log (trigger_phrase TEXT, tool_name TEXT, tool_args TEXT, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)')
        self.cursor.execute('CREATE TABLE IF NOT EXISTS learned_habits (trigger_phrase TEXT PRIMARY KEY, actions TEXT)')
        self.conn.commit()

    def add_message(self, role, content):
        self.cursor.execute("INSERT INTO history (role, content) VALUES (?, ?)", (role, content))
        self.conn.commit()

    def get_recent_history(self, limit=10):
        self.cursor.execute("SELECT role, content FROM history ORDER BY ROWID DESC LIMIT ?", (limit,))
        return list(reversed(self.cursor.fetchall()))

    def add_long_term_memory(self, text):
        embedding = self.embedding_model.encode(text).tolist()
        doc_id = str(self.memory_id_counter)
        self.collection.add(embeddings=[embedding], documents=[text], ids=[doc_id])
        self.memory_id_counter += 1
        print(f"[Memory]: Added '{text}' to long-term memory.")

    def retrieve_relevant_memories(self, query_text, top_k=3):
        if self.collection.count() == 0:
            return []
        query_embedding = self.embedding_model.encode(query_text).tolist()
        results = self.collection.query(query_embeddings=[query_embedding], n_results=top_k)
        return results['documents'][0] if results['documents'] else []

    def log_action(self, trigger_phrase, tool_name, tool_args):
        self.cursor.execute("INSERT INTO action_log (trigger_phrase, tool_name, tool_args) VALUES (?, ?, ?)",(trigger_phrase.lower(), tool_name, json.dumps(tool_args)))
        self.conn.commit()
        print(f"[Logger]: Logged action '{tool_name}' for trigger '{trigger_phrase}'.")

    def analyze_and_update_habits(self, confidence_threshold=0.75, min_occurrences=3):
        print("[Habits]: Analyzing action logs for patterns...")
        self.cursor.execute("SELECT trigger_phrase, tool_name, tool_args FROM action_log")
        logs = self.cursor.fetchall()
        patterns = defaultdict(list)
        for trigger, tool, args in logs:
            patterns[trigger].append(f"{tool}::{args}")
        for trigger, actions in patterns.items():
            if len(actions) < min_occurrences:
                continue
            action_counts = Counter(actions)
            most_common_action_str, count = action_counts.most_common(1)[0]
            if count / len(actions) >= confidence_threshold:
                tool_name, tool_args_str = most_common_action_str.split("::", 1)
                actions_json = json.dumps([{"tool_name": tool_name, "arguments": json.loads(tool_args_str)}])
                self.cursor.execute("INSERT OR REPLACE INTO learned_habits (trigger_phrase, actions) VALUES (?, ?)",(trigger, actions_json))
                print(f"[Habits]: Learned new habit for trigger '{trigger}'!")
        self.conn.commit()

    def get_habit(self, user_input):
        trigger = user_input.lower().strip().rstrip('.?!')
        self.cursor.execute("SELECT actions FROM learned_habits WHERE trigger_phrase = ?", (trigger,))
        result = self.cursor.fetchone()
        if result:
            return json.loads(result[0])
        return None
