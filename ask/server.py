"""The ask box service: one POST /ask/ taking {"question": str, "history": [{"role", "content"}...], "experiment": name}
("experiment" only on experiment pages) and returning {"answer": str} or {"error": str}; and POST /ask/note taking
{"text", "contact" (optional), "page"} and returning {"ok": true} or {"error": str}: a visitor note, stored only. Sonnet answers from one cached
system prompt: context.py for Home (rebuilt when a new result.json appears), experiment.py for an experiment page (that
experiment, its parent chain, the rules).
Limits: a daily USD guard from ASK_DAY_USD (set in a root-only systemd drop-in, never in the repo; unset = the box rests,
no call), counted from its own ledger lines; 20 questions/hour per visitor (X-Real-IP), 1,000 characters, last 6 messages.
Notes: 5/hour per visitor, 200/day in all, 2,000 characters, plain text, in notes.jsonl on depo1 (never on the site).
Every call: a ledger line in api-cost.jsonl and the full request + response + hashed IP in ask/log.jsonl on depo1.
Run: ASK_PORT=3130 .venv/bin/python ask/server.py  (binds 127.0.0.1)
"""
import datetime, hashlib, json, os, re, secrets, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic

sys.path.insert(0, os.path.dirname(__file__))
import context
import experiment

MODEL = "claude-sonnet-5-5"
PRICE = {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.50}  # USD per million tokens
LEDGER = "/mnt/depo1/omega/sim/api-cost.jsonl"
HOME = os.environ.get("ASK_HOME", "/mnt/depo1/omega/sim/ask")   # log.jsonl, salt, system/<sha>.txt (each system prompt version, once)
PER_HOUR, MAX_CHARS, MAX_HISTORY = 20, 1000, 6
MAX_TOKENS = 800   # about 100 words plus the page links (a 100-word answer with links was 378 tokens)
NOTES_PER_HOUR, NOTES_PER_DAY, NOTE_CHARS, CONTACT_CHARS = 5, 200, 2000, 200   # POST /ask/note
TAG = re.compile(r"<[a-zA-Z!/][^>]*>")                      # an HTML tag: notes are plain text only
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")

lock = threading.Lock()
recent = {}                                # (kind, hashed ip) -> request times in the last hour
notes_today = {"date": "", "n": 0}
prompt = {"stamp": None, "text": "", "sha": ""}
client = anthropic.Anthropic(api_key=open(os.environ.get("OMEGA_ANTHROPIC_KEY_FILE", "/etc/omega/anthropic_api_key")).read().strip())
os.makedirs(f"{HOME}/system", exist_ok=True)
if not os.path.exists(f"{HOME}/salt"):
    open(f"{HOME}/salt", "w").write(secrets.token_hex(16))
SALT = open(f"{HOME}/salt").read().strip()


def keep(text):
    """Saves each system prompt version once under its hash; returns the hash."""
    sha = hashlib.sha256(text.encode()).hexdigest()[:16]
    if not os.path.exists(f"{HOME}/system/{sha}.txt"):
        open(f"{HOME}/system/{sha}.txt", "w").write(text)
    return sha


def system_prompt(name=None):
    """Home: the whole-repo prompt, rebuilt when a result.json changes.
    An experiment page: that experiment's prompt, built on each question (a few small files)."""
    if name:
        text = experiment.build(name)
        if text is None:
            raise ValueError("Unknown experiment.")
        return text, keep(text)
    stamp = context.stamp()
    if stamp != prompt["stamp"]:
        text = context.build()
        prompt.update(stamp=stamp, text=text, sha=keep(text))
    return prompt["text"], prompt["sha"]


def day_usd():
    """The daily USD guard from ASK_DAY_USD (omega-main's root-only drop-in; no figure in the repo or as a default).
    None when unset or not a positive number: the box then rests (fail closed)."""
    try:
        value = float(os.environ.get("ASK_DAY_USD", ""))
    except ValueError:
        return None
    return value if 0 < value < float("inf") else None


def spent_today():
    today, total = datetime.date.today().isoformat(), 0.0
    if os.path.exists(LEDGER):
        for line in open(LEDGER):
            if '"talp-ask"' in line:
                row = json.loads(line)
                if row.get("who") == "talp-ask" and row["date"].startswith(today):
                    total += row["usd"]
    return total


def cost(u):
    return round((u.input_tokens * PRICE["input"] + u.output_tokens * PRICE["output"]
                  + (u.cache_read_input_tokens or 0) * PRICE["cache_read"]
                  + (u.cache_creation_input_tokens or 0) * PRICE["cache_write"]) / 1e6, 6)


def append(path, row):
    with lock, open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def limit(kind, who, per_hour, message):
    """Counts one request of this kind for this hashed IP; raises ValueError(message) past per_hour in the last hour."""
    now = time.time()
    with lock:
        times = [t for t in recent.get((kind, who), []) if now - t < 3600]
        if len(times) >= per_hour:
            raise ValueError(message)
        recent[(kind, who)] = times + [now]


def note(text, contact, page, who):
    """Stores a visitor note in notes.jsonl on depo1 (status "new": never shown on the site until approved).
    ask/notify.py, outside this sandbox, sends each new line to omega-main by bp. Raises ValueError for the visitor."""
    text = CONTROL.sub("", str(text or "").replace("\r\n", "\n")).strip()
    contact = CONTROL.sub(" ", str(contact or "")).strip()
    page = str(page or "")
    if not text or len(text) > NOTE_CHARS:
        raise ValueError(f"Please write a note of 1 to {NOTE_CHARS} characters.")
    if len(contact) > CONTACT_CHARS:
        raise ValueError(f"The name or contact can be at most {CONTACT_CHARS} characters.")
    if TAG.search(text) or TAG.search(contact):
        raise ValueError("Plain text only, please (no HTML).")
    if not re.fullmatch(r"/[\w./-]{0,200}", page):
        page = ""
    limit("note", who, NOTES_PER_HOUR, f"You sent {NOTES_PER_HOUR} notes in the last hour; please try again later.")
    today = datetime.date.today().isoformat()
    with lock:
        if notes_today["date"] != today:
            notes_today.update(date=today, n=0)
        if notes_today["n"] >= NOTES_PER_DAY:
            raise ValueError("The note box is full for today; please try again tomorrow.")
        notes_today["n"] += 1
    append(f"{HOME}/notes.jsonl", {"date": datetime.datetime.now().isoformat(timespec="seconds"),
                                   "id": secrets.token_hex(4), "ip_hash": who, "page": page, "text": text,
                                   "contact": contact, "status": "new"})


def ask(question, history, who, name=None):
    """Returns the answer text, or raises ValueError with a message for the visitor."""
    question = (question or "").strip()
    if not question or len(question) > MAX_CHARS:
        raise ValueError(f"Please ask a question of 1 to {MAX_CHARS} characters.")
    limit("ask", who, PER_HOUR, "You asked 20 questions in the last hour; please try again later.")
    guard = day_usd()
    if guard is None or spent_today() >= guard:
        raise ValueError("The ask box is resting today; please try again tomorrow.")
    turns = [{"role": h["role"], "content": str(h["content"])[:8000]} for h in history or []
             if isinstance(h, dict) and h.get("role") in ("user", "assistant")][-MAX_HISTORY:]
    while turns and turns[0]["role"] != "user":
        turns = turns[1:]
    system, sha = system_prompt(name)
    request = dict(model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": "medium"},
                   system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                   messages=turns + [{"role": "user", "content": question}])
    record = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "ip_hash": who, "experiment": name,
              "system_sha": sha,
              "request": {**request, "system": f"see {HOME}/system/{sha}.txt"}}
    try:
        response = client.messages.create(**request)
    except anthropic.APIError as e:
        append(f"{HOME}/log.jsonl", {**record, "error": f"{type(e).__name__}: {getattr(e, 'message', e)}"})
        raise ValueError("The model could not answer right now; please try again in a minute.")
    usd = cost(response.usage)
    append(LEDGER, {"date": record["date"], "model": MODEL, "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens, "cache_read_tokens": response.usage.cache_read_input_tokens,
                    "cache_write_tokens": response.usage.cache_creation_input_tokens, "usd": usd, "who": "talp-ask",
                    "what": f"ask box: {name}" if name else "ask box", "experiment": "ask box"})
    append(f"{HOME}/log.jsonl", {**record, "response": response.to_dict(), "usd": usd})
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    if response.stop_reason == "refusal":
        return "Sorry, I can't answer that one. Ask me about the experiments, methods or data instead."
    if response.stop_reason == "max_tokens":
        text += "\n\n(The answer was cut at the length limit; ask a narrower question for the rest.)"
    return text


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        route = self.path.rstrip("/")
        if route not in ("/ask", "/ask/note"):
            return self.reply(404, {"error": "not found"})
        ip = self.headers.get("X-Real-IP") or self.client_address[0]
        who = hashlib.sha256((SALT + ip).encode()).hexdigest()[:16]
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length") or 0), 200_000)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("Bad request.")
            if route == "/ask/note":
                note(body.get("text"), body.get("contact"), body.get("page"), who)
                return self.reply(200, {"ok": True})
            answer = ask(body.get("question"), body.get("history"), who, body.get("experiment") or None)
            self.reply(200, {"answer": answer})
        except ValueError as e:   # also bad JSON
            self.reply(400, {"error": str(e) if not isinstance(e, json.JSONDecodeError) else "Bad request."})

    def reply(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):   # no access log: it would hold raw IPs
        pass


if __name__ == "__main__":
    system_prompt()
    ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("ASK_PORT", "3130"))), Handler).serve_forever()
