# email_fetcher.py
import email
import imaplib
import os
import re
from email.header import decode_header

from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()

IMAP_HOST = os.getenv("IMAP_HOST", "imap.gmail.com")
# Single source of truth for mail credentials across the project. The legacy
# IMAP_USER / IMAP_PASS names are still honoured so old .env files keep working.
IMAP_USER = os.getenv("EMAIL_USER") or os.getenv("IMAP_USER")
IMAP_PASS = os.getenv("EMAIL_PASSWORD") or os.getenv("IMAP_PASS")

def _decode_header(value):
    if not value:
        return ""
    parts = decode_header(value)
    decoded = ""
    for part, enc in parts:
        if isinstance(part, bytes):
            try:
                decoded += part.decode(enc or "utf-8", errors="ignore")
            except Exception:
                decoded += part.decode("utf-8", errors="ignore")
        else:
            decoded += part
    return decoded

def _html_to_text(html):
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    # remove scripts/styles
    for s in soup(["script", "style"]):
        s.decompose()
    text = soup.get_text(separator="\n")
    # collapse spaces
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def _extract_text_from_msg(msg):
    if msg.is_multipart():
        parts = []
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition"))
            if ctype == "text/plain" and "attachment" not in disp:
                try:
                    return part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="ignore")
                except Exception:
                    parts.append(str(part.get_payload()))
            elif ctype == "text/html" and "attachment" not in disp:
                html = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", errors="ignore")
                return _html_to_text(html)
        return "\n".join(parts)
    else:
        ctype = msg.get_content_type()
        payload = msg.get_payload(decode=True)
        charset = msg.get_content_charset() or "utf-8"
        try:
            txt = payload.decode(charset, errors="ignore")
        except Exception:
            txt = str(payload)
        if ctype == "text/html":
            return _html_to_text(txt)
        return txt

def _simple_summarize(text, max_sentences=3):
    # Conservative, dependency-free extractive summarizer:
    if not text:
        return ""
    # split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    # keep first N non-empty sentences longer than a threshold
    chosen = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        # prefer lines that look informative
        chosen.append(s)
        if len(chosen) >= max_sentences:
            break
    return " ".join(chosen)

def fetch_unread_emails(limit=5):
    """Return list of dict {uid, from, subject, date, snippet, full_text} for unread messages."""
    if not IMAP_USER or not IMAP_PASS:
        raise RuntimeError("Mail credentials not configured: set EMAIL_USER and EMAIL_PASSWORD in .env")

    mail = imaplib.IMAP4_SSL(IMAP_HOST)
    mail.login(IMAP_USER, IMAP_PASS)
    mail.select("INBOX")
    # search for unseen
    typ, data = mail.search(None, "(UNSEEN)")
    ids = data[0].split()
    results = []
    # iterate most recent first
    for uid in reversed(ids[-limit:]):
        try:
            typ, msg_data = mail.fetch(uid, "(RFC822)")
            raw = msg_data[0][1]
            msg = email.message_from_bytes(raw)
            subj = _decode_header(msg.get("Subject"))
            frm = _decode_header(msg.get("From"))
            date = _decode_header(msg.get("Date"))
            body = _extract_text_from_msg(msg) or ""
            snippet = _simple_summarize(body, max_sentences=2)
            results.append({"uid": uid.decode() if isinstance(uid, bytes) else str(uid),
                            "from": frm, "subject": subj, "date": date,
                            "snippet": snippet, "full_text": body})
        except Exception as e:
            print("[email_fetcher] failed to fetch", uid, e)
    try:
        mail.close()
    except Exception as exc:  # noqa: S110 -- already logged out cleanly below
        print("[email_fetcher] close failed:", exc)
    mail.logout()
    return results

def fetch_unread_emails_summary(limit=5):
    msgs = fetch_unread_emails(limit=limit)
    if not msgs:
        return "No unread emails."
    out = []
    for m in msgs:
        out.append(f"From: {m['from']}\nSubject: {m['subject']}\nSnippet: {m['snippet']}\nDate: {m['date']}")
    return "\n\n".join(out)

# quick CLI test
if __name__ == "__main__":
    print(fetch_unread_emails_summary(5))
