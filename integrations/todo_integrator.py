# todo_integrator.py
import os
import sqlite3

import requests
from dotenv import load_dotenv

load_dotenv()

NOTION_TOKEN = os.getenv("NOTION_TOKEN")
NOTION_DB_ID = os.getenv("NOTION_DB_ID")
TODOIST_TOKEN = os.getenv("TODOIST_TOKEN")
_DATA_DIR = os.getenv("AXIS_DATA_DIR", "data")
os.makedirs(_DATA_DIR, exist_ok=True)
DB_FILE = os.path.join(_DATA_DIR, "tasks_local.db")

# --- local sqlite fallback ---
def _ensure_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS tasks (
                 id INTEGER PRIMARY KEY AUTOINCREMENT,
                 title TEXT,
                 due TEXT,
                 done INTEGER DEFAULT 0,
                 source TEXT,
                 created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                 )""")
    conn.commit()
    return conn

def create_task_local(title, due=None, source="local"):
    conn = _ensure_db()
    c = conn.cursor()
    c.execute("INSERT INTO tasks (title, due, source) VALUES (?, ?, ?)", (title, due, source))
    conn.commit()
    conn.close()
    return {"status": "ok", "source": "local"}

def list_tasks_local(limit=20):
    conn = _ensure_db()
    c = conn.cursor()
    c.execute("SELECT id, title, due, done, source, created_at FROM tasks WHERE done=0 ORDER BY created_at DESC LIMIT ?", (limit,))
    rows = c.fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "due": r[2], "done": bool(r[3]), "source": r[4], "created_at": r[5]} for r in rows]

# --- Todoist API wrapper (simple) ---
def create_task_todoist(title, due=None):
    if not TODOIST_TOKEN:
        return {"error": "no_token"}
    url = "https://api.todoist.com/rest/v1/tasks"
    headers = {"Authorization": f"Bearer {TODOIST_TOKEN}"}
    payload = {"content": title}
    if due:
        payload["due_string"] = str(due)
    r = requests.post(url, json=payload, headers=headers, timeout=10)
    if r.status_code == 200 or r.status_code == 201:
        return r.json()
    return {"error": r.text, "status_code": r.status_code}

def list_tasks_todoist(limit=20):
    if not TODOIST_TOKEN:
        return []
    url = "https://api.todoist.com/rest/v1/tasks"
    headers = {"Authorization": f"Bearer {TODOIST_TOKEN}"}
    r = requests.get(url, headers=headers, timeout=10)
    if r.status_code == 200:
        return r.json()[:limit]
    return []

# --- Notion API wrapper (very small) ---
def create_task_notion(title, due=None):
    if not NOTION_TOKEN or not NOTION_DB_ID:
        return {"error": "no_token"}
    url = "https://api.notion.com/v1/pages"
    headers = {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json"
    }
    body = {
        "parent": {"database_id": NOTION_DB_ID},
        "properties": {
            "Name": {"title": [{"text": {"content": title}}]}
        }
    }
    if due:
        body["properties"]["Due"] = {"date": {"start": due}}
    r = requests.post(url, json=body, headers=headers, timeout=10)
    if r.status_code in (200,201):
        return r.json()
    return {"error": r.text, "status_code": r.status_code}

def list_tasks_notion(limit=20):
    if not NOTION_TOKEN or not NOTION_DB_ID:
        return []
    url = f"https://api.notion.com/v1/databases/{NOTION_DB_ID}/query"
    headers = {
        "Authorization": f"Bearer {NOTION_TOKEN}",
        "Notion-Version": "2022-06-28",
        "Content-Type": "application/json"
    }
    r = requests.post(url, json={"page_size": limit}, headers=headers, timeout=10)
    if r.status_code == 200:
        data = r.json()
        results = []
        for p in data.get("results", []):
            title = ""
            props = p.get("properties", {})
            if "Name" in props and props["Name"].get("title"):
                title = "".join([t.get("plain_text","") for t in props["Name"]["title"]])
            results.append({"id": p.get("id"), "title": title})
        return results
    return []

# --- Unified functions ---
def create_task(title, due=None, prefer="notion"):
    # try preferred first, then Todoist, then local
    if prefer == "notion" and NOTION_TOKEN and NOTION_DB_ID:
        res = create_task_notion(title, due)
        if "error" not in res:
            return {"status": "ok", "source": "notion", "result": res}
    if TODOIST_TOKEN:
        res = create_task_todoist(title, due)
        if "error" not in res:
            return {"status": "ok", "source": "todoist", "result": res}
    res = create_task_local(title, due, source="local")
    return {"status": "ok", "source": "local", "result": res}

def list_tasks(limit=20):
    # combine: local + todoist + notion (prefers remote first)
    tasks = []
    if TODOIST_TOKEN:
        try:
            t = list_tasks_todoist(limit)
            tasks.extend([{"source":"todoist", "title":x.get("content") or x.get("title", "")} for x in t])
        except Exception as exc:
            print('[todo] backend unavailable:', exc)
    if NOTION_TOKEN and NOTION_DB_ID:
        try:
            n = list_tasks_notion(limit)
            tasks.extend([{"source":"notion", "title":x.get("title")} for x in n])
        except Exception as exc:
            print('[todo] backend unavailable:', exc)
    # fill from local if still empty
    if not tasks:
        tasks = [{"source":"local", **t} for t in list_tasks_local(limit)]
    return tasks

# quick CLI test
if __name__ == "__main__":
    print("Tasks:", list_tasks(10))
    print("Creating local test task:", create_task("Test from AXIS", due=None))
