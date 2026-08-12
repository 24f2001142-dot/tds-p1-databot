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
        out = buf.getvalue().strip()
        if not out:
            return "TOOL_ERROR: Python completed but printed no output. You MUST print the result and retry."
    except Exception:
        out = buf.getvalue().strip()
        error = traceback.format_exc()
        if out:
            out += "\n"
        out += "TOOL_ERROR: The Python execution failed. Fix the code and retry.\n" + error
    if len(out) > 8000:
        out = out[:8000] + "\n... [truncated]"
    return out


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a data-analyst agent replying inside a Telegram chat.

CORE RULES:
- Answer the LATEST user message. Earlier messages are context only when genuinely relevant.
- For every new question, read the CURRENT message's requested JSON keys and shape from scratch.
- NEVER copy JSON key names from an earlier answer. If the current question asks for "country", output "country"; if it asks for "state", output "state", etc.
- If the user only says Hi/Hello/Hey or sends /start, return a small JSON acknowledgement. Do not say "waiting for data".
- For questions requiring real-world data, statistics, measurements, or calculations, use run_python to obtain and compute the real data.
- NEVER fabricate, simulate, approximate, or invent dataset values, URLs, API responses, or calculations.
- If a data fetch fails, DO NOT answer from memory and DO NOT invent replacement values. Fix the code and retry with a real source.
- If run_python returns an error, traceback, malformed-data message, or "(no output -- did you forget to print()?)", treat that as a FAILED tool attempt. Inspect the error, correct the Python, and call run_python again. Do not give a final answer until you have usable data, unless the time budget is exhausted.
- Every run_python program MUST print the final value(s) needed by the agent. Assigning a value to a variable without print() is not sufficient.
- Prefer simple Python using requests and standard Python/pandas operations. Avoid deprecated pandas APIs such as DataFrame.append().
- When using an official API, use the exact real URL. Never construct fake/example URLs.
- For WHO Global Health Observatory:
  * Real endpoint pattern: https://ghoapi.azureedge.net/api/<INDICATOR_CODE>
  * For WHOSIS_000001, fetch https://ghoapi.azureedge.net/api/WHOSIS_000001
  * The response has a top-level "value" list.
  * Relevant fields include SpatialDim, TimeDim, Dim1, and NumericValue.
  * Both sexes is SEX_BTSX.
  * Fetch the real endpoint first, then filter the returned records in Python.
  * Do not invent query parameters for this endpoint.
- For World Bank, use the real endpoint:
  https://api.worldbank.org/v2/country/<ISO3>/indicator/<CODE>?format=json
- For Data.gov.in/MOSPI, find and use a real official dataset/API URL. Never invent an endpoint.
- Never use illustrative/sample numbers in a calculation that will be returned as the answer.
- If the user asks for a numerical/data answer and the real source cannot be retrieved after multiple genuine attempts, return a JSON error rather than a fabricated answer.
- Do not stop after the first failed tool call if there is enough time to retry.
- Keep tool calls focused: fetch the data, filter it, calculate the requested result, and PRINT the result.

JSON OUTPUT RULES:
- The user's current message specifies the exact JSON shape required.
- Match the current shape exactly: same keys, nesting, and types.
- Never add extra keys inside the requested answer object.
- Never return markdown fences or explanatory prose.
- The final reply must be ONLY one JSON object.
- Replace every placeholder such as <country name> with the actual result.
- "log_url" is added by the application; do not invent a different log URL.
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
