"""
Tool implementations backing the hybrid engine's tool route.

SECURITY NOTE
-------------
Every argument reaching these functions was extracted by an LLM from untrusted
user text, so it must be treated as hostile input. Two rules are enforced here:

  * No shell interpolation, ever. Subprocesses are launched with an argument
    list and ``shell=False``; app names are matched against an allow-list.
  * Filesystem tools are confined to a sandbox root (``AXIS_FILE_ROOT``,
    default the user's home directory) so a crafted prompt cannot read or move
    files elsewhere on the machine.
"""

import os
import platform
import re
import shutil
import smtplib
import subprocess
import time
from email.message import EmailMessage
from pathlib import Path

# Optional/heavy deps are imported lazily so that a single missing package does
# not disable the entire tool set. Each tool imports what it needs when called.
try:
    import pyautogui  # desktop control (type_text, press_hotkey, click)
except Exception:
    pyautogui = None


# --------------------------------------------------------------------------- #
# Filesystem sandbox
# --------------------------------------------------------------------------- #
def _sandbox_root() -> Path:
    return Path(os.getenv("AXIS_FILE_ROOT", str(Path.home()))).expanduser().resolve()


def _resolve_in_sandbox(path: str) -> Path:
    """
    Resolve `path` and guarantee it stays inside the sandbox root.

    Raises PermissionError on traversal attempts (``../../etc/passwd``,
    absolute paths outside the root, symlinks pointing out, etc.).
    """
    root = _sandbox_root()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise PermissionError(
            f"'{path}' is outside the permitted directory ({root}). "
            "Set AXIS_FILE_ROOT to widen the sandbox."
        )
    return resolved


# --------------------------------------------------------------------------- #
# Application launcher
# --------------------------------------------------------------------------- #
# Allow-list: friendly name -> argv per platform. Nothing outside this map is
# launched, which removes the shell-injection surface entirely.
_APP_ALLOWLIST = {
    "settings":       {"Windows": ["cmd", "/c", "start", "", "ms-settings:"]},
    "control panel":  {"Windows": ["control"]},
    "file explorer":  {"Windows": ["explorer"], "Darwin": ["open", "."],
                       "Linux": ["xdg-open", "."]},
    "explorer":       {"Windows": ["explorer"], "Darwin": ["open", "."],
                       "Linux": ["xdg-open", "."]},
    "calculator":     {"Windows": ["calc"], "Darwin": ["open", "-a", "Calculator"],
                       "Linux": ["gnome-calculator"]},
    "notepad":        {"Windows": ["notepad"], "Darwin": ["open", "-a", "TextEdit"],
                       "Linux": ["gedit"]},
    "task manager":   {"Windows": ["taskmgr"]},
    "terminal":       {"Windows": ["cmd"], "Darwin": ["open", "-a", "Terminal"],
                       "Linux": ["x-terminal-emulator"]},
    "browser":        {"Windows": ["cmd", "/c", "start", "", "https://duckduckgo.com"],
                       "Darwin": ["open", "https://duckduckgo.com"],
                       "Linux": ["xdg-open", "https://duckduckgo.com"]},
}

# Extra apps the user opts into, e.g. AXIS_EXTRA_APPS="spotify=spotify,code=code"
def _extra_apps() -> dict:
    raw = os.getenv("AXIS_EXTRA_APPS", "")
    out = {}
    for pair in raw.split(","):
        name, _, cmd = pair.partition("=")
        name, cmd = name.strip().lower(), cmd.strip()
        # Only bare executable names -- no arguments, no shell metacharacters.
        if name and cmd and re.fullmatch(r"[\w.\-]+", cmd):
            out[name] = {platform.system(): [cmd]}
    return out


def launch_app(app_name: str) -> str:
    """Launch a known desktop application. Only allow-listed apps are permitted."""
    if not isinstance(app_name, str) or not app_name.strip():
        return "Please tell me which application to open."

    key = app_name.strip().lower()
    table = {**_APP_ALLOWLIST, **_extra_apps()}
    entry = table.get(key)
    if entry is None:
        known = ", ".join(sorted(table))
        return (f"'{app_name}' is not on the allowed application list. "
                f"I can open: {known}. Add more via the AXIS_EXTRA_APPS env var.")

    argv = entry.get(platform.system())
    if not argv:
        return f"Opening '{app_name}' isn't supported on {platform.system()}."

    try:
        # shell=False (the default) -- argv is passed straight to the OS, so
        # nothing in `app_name` can ever be interpreted as a shell command.
        subprocess.Popen(argv, shell=False)
        return f"Opening {app_name}."
    except FileNotFoundError:
        return f"'{app_name}' doesn't appear to be installed."
    except Exception as e:
        return f"Sorry, I couldn't launch {app_name}. Error: {e}"

def type_text(text_to_type: str) -> str:
    if pyautogui is None:
        return "Desktop control needs 'pyautogui'. Install with: pip install pyautogui"
    try:
        time.sleep(2)
        pyautogui.write(text_to_type, interval=0.02)
        return "Text typed successfully."
    except Exception as e:
        return f"An error occurred while typing: {e}"

def press_hotkey(key1: str, key2: str) -> str:
    if pyautogui is None:
        return "Desktop control needs 'pyautogui'. Install with: pip install pyautogui"
    try:
        time.sleep(1)
        pyautogui.hotkey(key1, key2)
        return f"Pressed hotkey {key1}+{key2}."
    except Exception as e:
        return f"An error occurred while pressing hotkey: {e}"

def click_coordinates(x: int, y: int) -> str:
    if pyautogui is None:
        return "Desktop control needs 'pyautogui'. Install with: pip install pyautogui"
    try:
        pyautogui.click(x, y)
        return f"Clicked at coordinates ({x}, {y})."
    except Exception as e:
        return f"An error occurred while clicking: {e}"

def create_directory(path: str) -> str:
    try:
        target = _resolve_in_sandbox(path)
        target.mkdir(parents=True, exist_ok=True)
        return f"Directory created at '{target}'."
    except PermissionError as e:
        return str(e)
    except Exception as e:
        return f"Failed to create directory: {e}"

def rename_file(old_path: str, new_path: str) -> str:
    try:
        # Both ends must be inside the sandbox, so a file can't be moved out.
        src = _resolve_in_sandbox(old_path)
        dst = _resolve_in_sandbox(new_path)
        if not src.exists():
            return f"'{src}' does not exist."
        if dst.exists():
            return f"'{dst}' already exists; refusing to overwrite it."
        shutil.move(str(src), str(dst))
        return f"Renamed or moved '{src}' to '{dst}'."
    except PermissionError as e:
        return str(e)
    except Exception as e:
        return f"Failed to rename: {e}"

# Cap the walk so a prompt like "search / for x" can't hang the assistant.
_SEARCH_MAX_FILES = 200_000
_SEARCH_MAX_HITS = 50

def search_files(directory: str, filename: str) -> str:
    try:
        root = _resolve_in_sandbox(directory)
        if not root.is_dir():
            return f"'{root}' is not a directory."
        if not filename or not str(filename).strip():
            return "Please tell me which file name to look for."
        needle = str(filename).strip().lower()

        found, scanned = [], 0
        for dirpath, dirnames, files in os.walk(root):
            # Don't descend into hidden or dependency directories.
            dirnames[:] = [d for d in dirnames
                           if not d.startswith(".")
                           and d not in ("node_modules", "venv", "__pycache__")]
            for f in files:
                scanned += 1
                if f.lower() == needle:
                    found.append(os.path.join(dirpath, f))
                    if len(found) >= _SEARCH_MAX_HITS:
                        break
            if len(found) >= _SEARCH_MAX_HITS or scanned > _SEARCH_MAX_FILES:
                break

        if found:
            return "Found file at the following locations:\n" + "\n".join(found)
        return f"Could not find a file named '{filename}' in '{root}'."
    except PermissionError as e:
        return str(e)
    except Exception as e:
        return f"An error occurred while searching: {e}"

def summarize_text(text_to_summarize: str, question: str = None) -> str:
    print("[AXIS]: Using specialized summarization model 'axis-enron-v1'...")
    if question:
        task_instruction = f"Read the following text and provide a concise answer to the user's question.\n\nUSER QUESTION:\n{question}"
    else:
        task_instruction = "Read the following text and provide a concise summary of its key points."
    prompt = f"<s>[INST]\n{task_instruction}\n\nTEXT TO ANALYZE:\n{text_to_summarize}\n[/INST]\n"
    try:
        import ollama
        response = ollama.chat(model="axis-enron-v1", messages=[{'role': 'user', 'content': prompt}])
        return response['message']['content']
    except Exception as e:
        print(f"Error during summarization with fine-tuned model: {e}")
        return "I had trouble summarizing that text with my specialized model."

def browse_web(query: str) -> str:
    try:
        try:
            from duckduckgo_search import DDGS
        except Exception:
            try:
                from ddgs import DDGS  # package was renamed in newer versions
            except Exception:
                return ("Web search needs the 'duckduckgo-search' package. "
                        "Install it with: pip install duckduckgo-search")
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n".join([f"Title: {r['title']}\nSnippet: {r['body']}\n" for r in results])
    except Exception as e:
        return f"An error occurred while browsing: {e}"

# WMO weather interpretation codes -> human descriptions.
_WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog", 51: "light drizzle", 53: "moderate drizzle",
    55: "dense drizzle", 56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain", 66: "light freezing rain",
    67: "heavy freezing rain", 71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    77: "snow grains", 80: "slight rain showers", 81: "moderate rain showers",
    82: "violent rain showers", 85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}

def get_weather(city: str, units: str = "metric") -> str:
    """
    Current weather for a city using the free Open-Meteo API (no key required).
    `units`: 'metric' (C, km/h) or 'imperial' (F, mph).
    """
    try:
        import requests
    except Exception:
        return "Weather needs the 'requests' package. Install with: pip install requests"
    if not city or not str(city).strip():
        return "Please specify a city for the weather."
    city = str(city).strip()
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=15,
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"I couldn't find a place called '{city}'."
        loc = results[0]
        lat, lon = loc["latitude"], loc["longitude"]
        place = ", ".join(filter(None, [loc.get("name"), loc.get("admin1"), loc.get("country")]))

        imperial = str(units).lower().startswith("imp")
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                       "wind_speed_10m,weather_code",
        }
        if imperial:
            params.update(temperature_unit="fahrenheit", wind_speed_unit="mph")
        cur = requests.get("https://api.open-meteo.com/v1/forecast",
                           params=params, timeout=15).json().get("current", {})
        if not cur:
            return f"Weather data is unavailable for {place} right now."

        t_unit = "°F" if imperial else "°C"
        w_unit = "mph" if imperial else "km/h"
        desc = _WMO.get(cur.get("weather_code"), "unknown conditions")
        return (
            f"Weather in {place}: {desc}, {cur.get('temperature_2m')}{t_unit} "
            f"(feels like {cur.get('apparent_temperature')}{t_unit}), "
            f"humidity {cur.get('relative_humidity_2m')}%, "
            f"wind {cur.get('wind_speed_10m')} {w_unit}."
        )
    except Exception as e:
        return f"Couldn't fetch weather for {city}: {e}"

# --- NEW FUNCTION: Read Emails ---
def get_emails() -> str:
    """
    Fetches unread emails from the user's inbox using IMAP.
    Requires EMAIL_USER and EMAIL_PASSWORD to be set in .env file.
    Returns a formatted string of unread emails or an error message.
    """
    try:
        import email
        import imaplib
        from email.header import decode_header

        # Login using environment variables (host is configurable, not Gmail-only).
        username = os.getenv("EMAIL_USER")
        password = os.getenv("EMAIL_PASSWORD")
        if not username or not password:
            return "Email credentials not found. Please set them in your .env file."
        mail = imaplib.IMAP4_SSL(os.getenv("IMAP_HOST", "imap.gmail.com"))
        mail.login(username, password)

        # Select the inbox
        mail.select('inbox')

        # Search for unread emails (you can modify criteria)
        status, messages = mail.search(None, 'UNSEEN')
        if status != 'OK':
            return "Error fetching emails."

        email_ids = messages[0].split()
        if not email_ids:
            return "No unread emails."

        # Get the latest 3 emails
        num_emails = min(3, len(email_ids))
        unread_emails = []
        for i in range(num_emails):
            # Fetch the email ID in reverse order (latest first)
            email_id = email_ids[-(i+1)]
            status, msg_data = mail.fetch(email_id, '(RFC822)')
            if status != 'OK':
                continue # Skip if fetch fails

            # Parse the email
            msg = email.message_from_bytes(msg_data[0][1])
            # Decode subject
            subject = decode_header(msg['Subject'])[0][0]
            if isinstance(subject, bytes):
                subject = subject.decode()
            # Get sender
            sender = msg['From']
            # Get body (simple text extraction)
            body = ""
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        body = part.get_payload(decode=True).decode('utf-8', errors='ignore')
                        break
            else:
                body = msg.get_payload(decode=True).decode('utf-8', errors='ignore')
            # Limit body length for brevity
            body = body[:200] + "..." if len(body) > 200 else body
            unread_emails.append(f"From: {sender}\nSubject: {subject}\nBody Preview: {body}\n")

        # Close the connection
        mail.close()
        mail.logout()

        if not unread_emails:
            return "No unread emails found."
        # Return a clear, formatted message
        return "Here are your unread emails:\n---\n" + "\n---\n".join(unread_emails)

    except Exception as e:
        return f"Error fetching emails: {e}"

# --- NEW FUNCTION: Send Email ---
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _recipient_allowed(recipient: str) -> bool:
    """
    Outbound mail is opt-in. AXIS_EMAIL_ALLOWLIST is a comma-separated list of
    addresses or `@domain.com` suffixes; empty means sending is disabled.

    Sending mail is the highest-impact tool in the set and its arguments come
    from LLM-parsed user text, so an unrestricted version is a ready-made
    exfiltration channel for prompt injection (e.g. a malicious document
    ingested via `ingest_document` telling the model to mail its contents out).
    """
    allow = [a.strip().lower() for a in os.getenv("AXIS_EMAIL_ALLOWLIST", "").split(",") if a.strip()]
    if not allow:
        return False
    r = recipient.strip().lower()
    return any(r == a or (a.startswith("@") and r.endswith(a)) for a in allow)


def send_email(recipient: str, subject: str, body: str) -> str:
    """
    Sends an email using SMTP.

    Requires EMAIL_USER / EMAIL_PASSWORD (a Gmail App Password) and an explicit
    AXIS_EMAIL_ALLOWLIST. Disabled by default.
    """
    try:
        sender_email = os.getenv("EMAIL_USER")
        sender_password = os.getenv("EMAIL_PASSWORD")
        if not sender_email or not sender_password:
            return "Email credentials not found. Please set them in your .env file."

        recipient = (recipient or "").strip()
        if not _EMAIL_RE.match(recipient):
            return f"'{recipient}' is not a valid email address."
        if not _recipient_allowed(recipient):
            return (f"Sending to {recipient} is not permitted. Add the address (or "
                    "'@domain.com') to AXIS_EMAIL_ALLOWLIST in your .env to enable it.")

        # Strip CR/LF from the headers -- otherwise a crafted subject can inject
        # extra headers (Bcc, etc.) into the outgoing message.
        subject = re.sub(r"[\r\n]+", " ", str(subject or ""))[:200]

        msg = EmailMessage()
        msg.set_content(body)
        msg['Subject'] = subject
        msg['From'] = sender_email
        msg['To'] = recipient
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(sender_email, sender_password)
            smtp.send_message(msg)
        return "Email sent successfully."
    except Exception as e:
        print(f"Error sending email: {e}")  # Add detailed error logging
        return f"Failed to send email: {e}"

def chunk_text(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# Refuse to slurp an enormous file into memory on an LLM's say-so.
_INGEST_MAX_BYTES = 25 * 1024 * 1024


def ingest_document(filepath: str) -> list:
    try:
        path = _resolve_in_sandbox(filepath)
    except PermissionError as e:
        return [str(e)]
    if not path.is_file():
        return ["Error: File not found at the specified path."]
    if path.stat().st_size > _INGEST_MAX_BYTES:
        return [f"Error: File is larger than {_INGEST_MAX_BYTES // (1024 * 1024)} MB."]
    filepath = str(path)
    text = ""
    try:
        if filepath.lower().endswith('.pdf'):
            import PyPDF2
            with open(filepath, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    text += page.extract_text() or ""
        elif filepath.lower().endswith('.txt'):
            with open(filepath, encoding='utf-8') as f:
                text = f.read()
        else:
            return ["Error: Unsupported file type. Please provide a .txt or .pdf file."]
        if not text:
            return ["Error: Could not extract any text from the document."]
        return chunk_text(text)
    except Exception as e:
        return [f"An error occurred during ingestion: {e}"]
