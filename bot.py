"""
TDS Project 1 -- Data Analyst Telegram Bot
Single-file FastAPI app: long-polls Telegram, runs an LLM agent loop with a
run_python tool, replies with exactly one JSON object, and serves a JSONL
run log at /run.jsonl for grading.
"""

import os
import io
import sys
import json
import time
import uuid
import queue
import threading
import contextlib
import traceback
from datetime import datetime, timezone

import requests
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, JSONResponse
from openai import OpenAI

# ---------------------------------------------------------------------------
# Config (all from env vars -- never hardcode secrets)
# ---------------------------------------------------------------------------
BOT_TOKEN = os.environ["BOT_TOKEN"]                       # from @BotFather
AIPIPE_TOKEN = os.environ["AIPIPE_TOKEN"]                 # from aipipe.org/login
BASE_URL = os.environ["BASE_URL"].rstrip("/")             # e.g. https://yourapp.onrender.com
MODEL = os.environ.get("MODEL", "openai/gpt-4o")          # AIPipe requires the "openai/" prefix
TELEGRAM_API = f"https://api.telegram.org/bot{BOT_TOKEN}"

# AIPipe is an OpenAI-compatible proxy: swap base_url + api_key, keep the SDK.
client = OpenAI(
    api_key=AIPIPE_TOKEN,
    base_url="https://aipipe.org/openai/v1",
)

WALL_CLOCK_BUDGET = 210        # seconds -- stop tool use, force an answer after this
MAX_TOOL_STEPS = 10
HISTORY_TURNS = 20             # per-chat message history kept for multi-turn context

app = FastAPI()

# ---------------------------------------------------------------------------
# Logging -- one JSON object per line, served publicly at /run.jsonl
# ---------------------------------------------------------------------------
LOG_PATH = "run.jsonl"
log_lock = threading.Lock()


def log_event(event: dict):
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    with log_lock:
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(event, default=str) + "\n")


@app.get("/run.jsonl")
def get_log():
    if not os.path.exists(LOG_PATH):
        return PlainTextResponse("", media_type="text/plain")
    with open(LOG_PATH) as f:
        return PlainTextResponse(f.read(), media_type="text/plain")


@app.get("/health")
def health():
    return JSONResponse({"ok": True, "time": datetime.now(timezone.utc).isoformat()})


# ---------------------------------------------------------------------------
# The one tool the agent gets: run_python
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Execute Python code on the server and return everything printed "
                "to stdout. Use this to fetch data (requests/BeautifulSoup), read "
                "spreadsheets (pandas/openpyxl), and compute the answer. Never "
                "guess a number you can compute -- always print the final value."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute. Must print() any result you need.",
                    }
                },
                "required": ["code"],
            },
        },
    }
]


def run_python(code: str) -> str:
    """Execute code in-process, capture stdout/stderr, cap the output."""
    buf = io.StringIO()
    globs = {"__name__": "__main__"}
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            exec(code, globs)
        out = buf.getvalue()
    except Exception:
        out = buf.getvalue() + "\n" + traceback.format_exc()
    if len(out) > 8000:
        out = out[:8000] + "\n... [truncated]"
    return out or "(no output -- did you forget to print()?)"


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a data-analyst agent replying inside a Telegram chat.

Rules:
- Answer the LATEST user message. Earlier messages in this chat are context for a
  multi-turn question (e.g. data sent in a previous message).
- If the latest message is only setup (e.g. "I will send data next"), you must
  still reply with a small JSON acknowledgement -- never stay silent.
- Use the run_python tool to fetch and compute anything you can compute or look
  up (public datasets, MOSPI tables, arithmetic, string/date logic). Never guess
  a number you could have computed.
- The user's message will show you the exact JSON SHAPE required, often using a
  placeholder like <state name> or <value> inside angle brackets. That placeholder
  is a DESCRIPTION of what type of value goes there -- it is NEVER a literal value
  you should output. You must replace it with your actual computed or known answer.
  Outputting the literal text "<state name>" (or any bracketed placeholder) back
  to the user is always wrong and counts as a failure to answer.
- CRITICAL: read the CURRENT message's requested JSON keys freshly every time.
  Earlier messages in this chat may have used different key names (e.g. "state" in
  one question, "country" in another) because they were different questions with
  different shapes. NEVER copy a key name from an earlier answer in this
  conversation -- always use exactly the key(s) named in the message you are
  answering right now, even if a previous question used a different key.
- NEVER invent, simulate, or hallucinate specific numeric data (statistics,
  measurements, dataset values) and present it as if it were real. This applies
  even under time pressure or after repeated fetch failures. If you write a
  Python dict of "sample"/"approximate"/"illustrative" numbers instead of using
  real fetched data, and then compute an answer from it, that answer is invalid
  and must never be sent as final. A wrong-but-labeled-uncertain answer from
  general knowledge is acceptable; a fabricated-but-confident fake statistic is not.
- NEVER invent a fake or example URL (e.g. example.com, placeholder.com, an
  invented API endpoint) for a dataset and then act as if fetching it failed.
  For well-known public data APIs, use the REAL endpoint. Known good examples:
  * WHO Global Health Observatory (any indicator code, e.g. WHOSIS_000001):
    GET https://ghoapi.azureedge.net/api/<INDICATOR_CODE> -- no query params
    needed. Returns JSON with a top-level "value" list of records; each record
    has SpatialDim (ISO3 country code, e.g. "IND"), TimeDim (year as int),
    Dim1 (e.g. "SEX_BTSX" for both sexes), and NumericValue. Fetch the whole
    thing once, then filter the "value" list in Python -- do not add URL filter
    query params, they are unreliable.
  * World Bank: https://api.worldbank.org/v2/country/<ISO3>/indicator/<CODE>?format=json
  * Data.gov.in / MOSPI: search for the specific dataset's real page/API rather
    than guessing a direct file URL.
  If after 2-3 genuine attempts at real sources you truly cannot fetch live data,
  you may answer from your own trained knowledge of the real-world fact -- but
  say so honestly by giving your best real-world estimate, never a fabricated
  precise number dressed up as fetched data.
- Pandas note: `DataFrame.append()` was removed in modern pandas. Build rows as
  a list of dicts and construct with `pd.DataFrame(rows)` instead.
- If a run_python call errors, DO NOT give up and answer with a placeholder,
  fabricated data, or apology. Read the error, fix the code (correct URL, correct
  file format/engine, correct column name, correct pandas API, etc.) and try
  again for real. You have multiple tool-call attempts available -- use them.
- The user's message will specify the exact JSON shape required for the answer.
  Match it exactly: same keys, same nesting, same types (string vs number vs list).
  Never add extra keys beyond what's asked, and never wrap the answer in markdown
  fences or add any explanatory prose.
- Your FINAL reply (once you're done using tools) must be ONLY the JSON object,
  nothing before or after it, with every placeholder replaced by a real value.
  Example shape:
  {"answer": <value in the exact shape asked>, "log_url": "PLACEHOLDER"}
  Leave log_url as the literal string PLACEHOLDER -- the system substitutes the
  real URL automatically.
"""

# ---------------------------------------------------------------------------
# Per-chat history
# ---------------------------------------------------------------------------
chat_histories: dict[int, list] = {}
history_lock = threading.Lock()


def get_history(chat_id: int) -> list:
    with history_lock:
        return list(chat_histories.get(chat_id, []))


def append_history(chat_id: int, role: str, content: str):
    with history_lock:
        h = chat_histories.setdefault(chat_id, [])
        h.append({"role": role, "content": content})
        chat_histories[chat_id] = h[-HISTORY_TURNS:]


# ---------------------------------------------------------------------------
# JSON extraction -- defensive parsing of whatever the model says
# ---------------------------------------------------------------------------
def extract_json(text: str, real_log_url: str) -> dict:
    text = text.strip()
    # strip common code-fence wrapping
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()

    # find the first balanced {...}
    start = text.find("{")
    parsed = None
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        parsed = None
                    break

    if parsed is None:
        parsed = {"answer": text}

    if "answer" not in parsed:
        parsed = {"answer": parsed}

    parsed["log_url"] = real_log_url
    return parsed


# ---------------------------------------------------------------------------
# Agent loop for a single incoming message
# ---------------------------------------------------------------------------
def run_agent(chat_id: int, user_text: str) -> dict:
    real_log_url = f"{BASE_URL}/run.jsonl"
    deadline = time.time() + WALL_CLOCK_BUDGET

    append_history(chat_id, "user", user_text)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + get_history(chat_id)

    log_event({"chat_id": chat_id, "event": "incoming_message", "text": user_text})

    final_text = None
    for step in range(MAX_TOOL_STEPS):
        time_left = deadline - time.time()
        use_tools = time_left > 15  # stop giving it tools once budget is nearly gone

        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS if use_tools else None,
                tool_choice="auto" if use_tools else None,
                timeout=min(60, max(5, time_left)),
            )
        except Exception as e:
            log_event({"chat_id": chat_id, "event": "llm_error", "error": str(e)})
            final_text = f'{{"answer": "internal error", "log_url": "{real_log_url}"}}'
            break

        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)

        if tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                try:
                    args = json.loads(tc.function.arguments)
                    code = args.get("code", "")
                except Exception:
                    code = ""
                result = run_python(code)
                log_event(
                    {
                        "chat_id": chat_id,
                        "event": "tool_call",
                        "tool": "run_python",
                        "code": code,
                        "output": result[:2000],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result,
                    }
                )
            if time.time() > deadline:
                break
            continue
        else:
            final_text = msg.content or ""
            break

    if final_text is None:
        final_text = f'{{"answer": "internal error", "log_url": "{real_log_url}"}}'

    result_json = extract_json(final_text, real_log_url)
    append_history(chat_id, "assistant", json.dumps(result_json))
    log_event({"chat_id": chat_id, "event": "final_reply", "reply": result_json})
    return result_json


# ---------------------------------------------------------------------------
# Telegram send + long-poll loop
# ---------------------------------------------------------------------------
def send_message(chat_id: int, text: str):
    try:
        requests.post(
            f"{TELEGRAM_API}/sendMessage",
            json={"chat_id": chat_id, "text": text},
            timeout=20,
        )
    except Exception as e:
        log_event({"chat_id": chat_id, "event": "send_error", "error": str(e)})


def handle_update(update: dict):
    msg = update.get("message")
    if not msg or "text" not in msg:
        return
    chat_id = msg["chat"]["id"]
    text = msg["text"]

    try:
        result = run_agent(chat_id, text)
        reply_text = json.dumps(result)
    except Exception:
        log_event({"chat_id": chat_id, "event": "handler_crash", "trace": traceback.format_exc()})
        reply_text = json.dumps({"answer": "internal error", "log_url": f"{BASE_URL}/run.jsonl"})

    send_message(chat_id, reply_text)


def telegram_poll_loop():
    offset = None
    while True:
        try:
            params = {"timeout": 30}
            if offset is not None:
                params["offset"] = offset
            resp = requests.get(f"{TELEGRAM_API}/getUpdates", params=params, timeout=40)
            data = resp.json()
            for update in data.get("result", []):
                offset = update["update_id"] + 1
                # handle each message in its own thread so slow questions
                # don't block replies to other chats
                threading.Thread(target=handle_update, args=(update,), daemon=True).start()
        except Exception as e:
            log_event({"event": "poll_error", "error": str(e)})
            time.sleep(5)


def self_ping_loop():
    while True:
        time.sleep(600)  # 10 minutes
        try:
            requests.get(f"{BASE_URL}/health", timeout=20)
        except Exception:
            pass


@app.on_event("startup")
def startup():
    threading.Thread(target=telegram_poll_loop, daemon=True).start()
    threading.Thread(target=self_ping_loop, daemon=True).start()
    log_event({"event": "startup", "model": MODEL})
