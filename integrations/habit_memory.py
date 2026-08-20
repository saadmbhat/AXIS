# habit_memory.py
import os
import sqlite3
import time
from datetime import datetime, timedelta

# Local, on-device store. Override the location with AXIS_DATA_DIR.
_DATA_DIR = os.getenv("AXIS_DATA_DIR", "data")
os.makedirs(_DATA_DIR, exist_ok=True)
DB = os.path.join(_DATA_DIR, "habit_memory.db")

def _conn():
    c = sqlite3.connect(DB)
    return c

def init_db():
    conn = _conn()
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS habits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE,
                    last_ts INTEGER,
                    streak INTEGER DEFAULT 0,
                    times_total INTEGER DEFAULT 0
                   )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS habit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    habit_id INTEGER,
                    ts INTEGER,
                    note TEXT
                   )""")
    conn.commit()
    conn.close()

def record_habit(name, note=None):
    now = int(time.time())
    conn = _conn()
    cur = conn.cursor()
    # ensure exists
    cur.execute("SELECT id, last_ts, streak FROM habits WHERE name=?", (name,))
    row = cur.fetchone()
    if row is None:
        cur.execute("INSERT INTO habits (name, last_ts, streak, times_total) VALUES (?, ?, ?, ?)", (name, now, 1, 1))
        habit_id = cur.lastrowid
        new_streak = 1
    else:
        habit_id, last_ts, streak = row
        last_date = datetime.fromtimestamp(last_ts).date() if last_ts else None
        today = datetime.fromtimestamp(now).date()
        # if last action was yesterday, increment streak; if same day, keep streak; otherwise reset
        if last_date == today:
            new_streak = streak
        elif last_date == (today - timedelta(days=1)):
            new_streak = streak + 1
        else:
            new_streak = 1
        cur.execute("UPDATE habits SET last_ts=?, streak=?, times_total = times_total + 1 WHERE id=?", (now, new_streak, habit_id))
    cur.execute("INSERT INTO habit_log (habit_id, ts, note) VALUES (?, ?, ?)", (habit_id, now, note))
    conn.commit()
    conn.close()
    return {"habit": name, "streak": new_streak}

def get_habits():
    conn = _conn()
    cur = conn.cursor()
    cur.execute("SELECT id, name, last_ts, streak, times_total FROM habits ORDER BY times_total DESC")
    rows = cur.fetchall()
    conn.close()
    res = []
    for r in rows:
        res.append({"id": r[0], "name": r[1], "last_ts": r[2], "streak": r[3], "times_total": r[4]})
    return res

def time_since_last(name):
    conn = _conn()
    cur = conn.cursor()
    cur.execute("SELECT last_ts FROM habits WHERE name=?", (name,))
    row = cur.fetchone()
    conn.close()
    if not row or not row[0]:
        return None
    delta = int(time.time()) - int(row[0])
    return delta  # seconds

def recommend_nudges(max_items=5):
    # simple rules:
    # - if user hasn't done "break" habit in >4 hours, remind to take a break
    # - list habits with low streaks to encourage
    res = []
    now = int(time.time())
    # ensure DB exists
    init_db()
    habits = get_habits()
    for h in habits:
        last = h["last_ts"] or 0
        since = now - last
        # remind for breaks (habit named "take_break" or similar)
        if h["name"].lower() in ("take_break", "break") and since > 60 * 60 * 4:
            res.append({"type": "break", "habit": h["name"], "since_hours": since // 3600, "msg": "You have not taken a break for over 4 hours."})
        # gentle nudge if streak is low
        if h["streak"] <= 2:
            res.append({"type": "encourage", "habit": h["name"], "streak": h["streak"], "msg": f"Keep going on {h['name']}. Current streak {h['streak']}."})
        if len(res) >= max_items:
            break
    return res

# CLI quick test
if __name__ == "__main__":
    init_db()
    print(record_habit("take_break", note="stretch"))
    print(get_habits())
    print(recommend_nudges())
