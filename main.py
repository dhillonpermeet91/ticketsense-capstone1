# 0.1  Install anything missing (Colab already has most of these). Safe to re-run.
import importlib
import subprocess
import sys

# 0.2  Imports
import asyncio
import copy
import hashlib
import json
import os
import random
import re
import statistics
import tempfile
import time
import uuid
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from openai import (OpenAI, AsyncOpenAI, RateLimitError, APITimeoutError, APIConnectionError,
                    InternalServerError, AuthenticationError, BadRequestError)
from datasets import load_dataset
from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import uvicorn
from copy import deepcopy
from datetime import date, datetime
from itertools import count

from fastapi.responses import FileResponse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

for package in ["openai", "datasets", "fastapi", "httpx", "pydantic"]:
    try:
        importlib.import_module(package)
    except ImportError:
        print(f"installing {package} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
print("packages ready")


START_TIME = time.time()
print("imports ok")

# 0.3  Find the key (never printed).
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"


def find_groq_key():
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    return None                        # never prompt outside Colab: a headless run would hang


_groq_key = find_groq_key()
if _groq_key is None:
    raise RuntimeError("No Groq API key found. Add GROQ_API_KEY to Colab Secrets (CASE_STUDY.md, section 3), "
                       "switch on notebook access, and run this cell again.")
print("Groq key found (not printed)")


# 0.4  Clients, cache, usage log, pacing, llm() / allm() and the test doubles.
SAVE_CACHE_TO_DRIVE = True   # the one setting you may change: True keeps the answer cache in Google Drive across sessions

HTTP_TIMEOUT_S = 30
MAX_TOKENS = 800


def make_clients():
    return (OpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S),
            AsyncOpenAI(base_url=GROQ_BASE_URL, api_key=_groq_key, max_retries=0, timeout=HTTP_TIMEOUT_S))


client, aclient = make_clients()

try:
    _available = {m.id for m in client.models.list().data}
    for _m in (SMALL, LARGE):
        print(f"{_m}: {'available' if _m in _available else 'NOT AVAILABLE to this key'}")
except AuthenticationError:
    raise RuntimeError("Groq rejected the key (401). Check the GROQ_API_KEY secret and run cell 0.3 again.") from None

# --- disk cache: $TS_CACHE_DIR if set; Colab -> Drive (if SAVE_CACHE_TO_DRIVE) or ./.cache; else the temp folder ---
def pick_cache_dir():
    if os.environ.get("TS_CACHE_DIR"):
        return os.environ["TS_CACHE_DIR"]
    return ".cache"


CACHE_DIR = pick_cache_dir()
CACHE_PATH = os.path.join(CACHE_DIR, "llm_cache.json")
os.makedirs(CACHE_DIR, exist_ok=True)
try:
    with open(CACHE_PATH, encoding="utf8") as f:
        CACHE = json.load(f)
except (FileNotFoundError, json.JSONDecodeError):
    CACHE = {}
print(f"cache: {len(CACHE)} saved answers")


def _save_cache():
    tmp = CACHE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(CACHE, f, ensure_ascii=False)
    os.replace(tmp, CACHE_PATH)


def _request(model, messages, json_mode, max_tokens):
    kwargs = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    if model.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}   # think briefly; extra_body works with any SDK version
    return kwargs


def _cache_key(model, messages, json_mode, max_tokens):
    blob = json.dumps({"model": model, "messages": messages, "json_mode": json_mode, "max_tokens": max_tokens,
                       "temperature": 0, "reasoning_effort": "low"}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf8")).hexdigest()


USAGE = []   # one dict per call: call_id, model, prompt_tokens, completion_tokens, latency_ms, cached

# --- free-tier pacing: a rolling 60-second window per model ---
TPM_BUDGET = 6500    # tokens per minute we allow ourselves per model (free plan: 8,000; Groq counts a margin)
RPM_BUDGET = 25      # requests per minute (free plan: 30)
_WINDOW = {}         # model -> list of {"t": time, "tokens": n, "settled": bool}
_DAILY_WARNED = []


def _estimate_tokens(messages):
    return int(sum(len(str(m["content"])) for m in messages) / 4) + 200   # ~4 characters per token + the answer


def _try_reserve(model, est):
    now = time.time()
    window = [e for e in _WINDOW.get(model, []) if now - e["t"] < 60]
    _WINDOW[model] = window
    used = sum(e["tokens"] for e in window)
    if not window or (used + est <= TPM_BUDGET and len(window) < RPM_BUDGET):
        entry = {"t": now, "tokens": est, "settled": False}
        window.append(entry)
        return 0.0, entry
    return window[0]["t"] + 60.05 - now, None


def _settle(model, tokens):
    for e in _WINDOW.get(model, []):
        if not e["settled"]:
            e["tokens"], e["settled"] = tokens, True
            return
    _WINDOW.setdefault(model, []).append({"t": time.time(), "tokens": tokens, "settled": True})


def _wait_for_room(model, messages):
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        time.sleep(wait)


async def pace(model, messages):
    """Async pacing (live only). Call it right before each attempt, OUTSIDE your timeout.
    No wait when the answer is already in the cache (default JSON mode and max_tokens)."""
    if _cache_key(model, messages, True, MAX_TOKENS) in CACHE:
        return
    est = _estimate_tokens(messages)
    while True:
        wait, entry = _try_reserve(model, est)
        if entry:
            return
        await asyncio.sleep(wait)


RETRYABLE = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
MAX_TRIES = 3


def retry_after_of(err):
    """The retry-after header (seconds) of a 429, or None."""
    response = getattr(err, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _backoff(attempt, retry_after=None):
    if retry_after is not None:
        return min(retry_after, 60.0) + random.uniform(0, 1)
    return min(20, 2 ** attempt) + random.uniform(0, 1)


def _note_daily_limit(err):
    if "per day" in str(err).lower() and not _DAILY_WARNED:
        _DAILY_WARNED.append(1)
        print("⚠️  Groq says the DAILY token limit (TPD) is used up for this model. Calls will fall back until it "
              "resets. Re-runs of finished cells are free thanks to the cache.")


def _finish(model, messages, response, t0, call_id, key, use_cache):
    content = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    reply = {"content": content, "model": model,
             "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
             "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
             "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "cached": False}
    reply["tokens"] = reply["prompt_tokens"] + reply["completion_tokens"]
    if use_cache:
        _settle(model, reply["tokens"])
        if content:                       # never cache an empty answer
            CACHE[key] = {k: reply[k] for k in ("content", "prompt_tokens", "completion_tokens", "latency_ms")}
            _save_cache()
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": reply["prompt_tokens"],
                  "completion_tokens": reply["completion_tokens"], "latency_ms": reply["latency_ms"],
                  "cached": False, "live": use_cache})
    return reply


def _from_cache(model, key, call_id):
    hit = CACHE[key]
    reply = {**hit, "model": model, "cached": True, "tokens": hit["prompt_tokens"] + hit["completion_tokens"]}
    USAGE.append({"call_id": call_id, "model": model, "prompt_tokens": hit["prompt_tokens"],
                  "completion_tokens": hit["completion_tokens"], "latency_ms": hit["latency_ms"],
                  "cached": True, "live": True})
    return reply


def llm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Sync model call: cache -> pacing -> request -> retry on 429/timeout/5xx (honours retry-after).
    Returns {"content", "model", "prompt_tokens", "completion_tokens", "tokens", "latency_ms", "cached"}.
    `use` swaps the client. Errors that are not worth retrying, and the last failure, are raised."""
    use = use or client
    live = use is client
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    for attempt in range(1, MAX_TRIES + 1):
        if live:
            _wait_for_room(model, messages)
        t0 = time.perf_counter()
        try:
            response = use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
        except RETRYABLE as err:
            _note_daily_limit(err)
            if attempt == MAX_TRIES:
                raise
            wait = _backoff(attempt, retry_after_of(err))
            print(f"  ↻ {type(err).__name__} on {model}; retrying in {wait:.0f}s")
            time.sleep(wait)
            continue
        return _finish(model, messages, response, t0, call_id, key, live)


async def allm(messages, model, json_mode=True, max_tokens=MAX_TOKENS, call_id=None, use=None):
    """Async model call: ONE attempt, no retries, no pacing (you add both in Part 5). Same return dict as llm()."""
    use = use or aclient
    live = use is aclient
    key = _cache_key(model, messages, json_mode, max_tokens)
    if live and key in CACHE:
        return _from_cache(model, key, call_id)
    t0 = time.perf_counter()
    try:
        response = await use.chat.completions.create(**_request(model, messages, json_mode, max_tokens))
    except RETRYABLE as err:
        _note_daily_limit(err)
        raise
    return _finish(model, messages, response, t0, call_id, key, live)


# --- test doubles (FakeAI): same signatures as llm() / allm() ---
try:
    import httpx2 as _http                 # newer openai releases are built on httpx2
except ImportError:
    import httpx as _http


def make_api_error(kind):
    """Build the real openai exception objects, as the SDK would raise them."""
    request = _http.Request("POST", GROQ_BASE_URL + "/chat/completions")
    if kind == "429":
        response = _http.Response(429, headers={"retry-after": "1"}, request=request)
        return RateLimitError("Rate limit reached (simulated)", response=response, body=None)
    if kind == "timeout":
        return APITimeoutError(request=request)
    if kind == "500":
        return InternalServerError("Server error (simulated)", response=_http.Response(500, request=request),
                                   body=None)
    raise ValueError(kind)


def garbage_llm(messages, model, **kwargs):
    """An off-script model: the answer is not JSON. No tokens used."""
    return {"content": "Sure! I think this is about an order :)", "model": model, "prompt_tokens": 0,
            "completion_tokens": 0, "tokens": 0, "latency_ms": 0.0, "cached": False}


def broken_llm(messages, model, **kwargs):
    """The model is down: every call raises a 500."""
    raise make_api_error("500")


FLAKY_FAILURES = ["429", "timeout"]   # what each new request hits before it gets through
_flaky_seen = {}


def reset_flaky():
    _flaky_seen.clear()


async def flaky_allm(messages, model, **kwargs):
    """Like allm(), but each distinct request fails with a 429, then a timeout, before it reaches Groq."""
    key = json.dumps(messages, sort_keys=True)
    tries = _flaky_seen.get(key, 0)
    _flaky_seen[key] = tries + 1
    if tries < len(FLAKY_FAILURES):
        raise make_api_error(FLAKY_FAILURES[tries])
    return await allm(messages, model, **kwargs)


print(f"SMALL = {SMALL}   LARGE = {LARGE}")

# 0.5  Prices, cost, small helpers (tables, percentiles, JSON logs, a tiny test runner).
# Groq on-demand list prices, USD per 1M tokens, as shown on console.groq.com/docs/models on 2026-12-08.
# Prices change: check that page. The free plan costs $0; these numbers tell you what Kartly would pay at scale.
PRICES = {
    "openai/gpt-oss-20b": {"input": 0.17, "output": 0.36},
    "openai/gpt-oss-120b": {"input": 0.33, "output": 0.71},
}


def estimate_cost(input_tokens, output_tokens, input_price, output_price):
    """Cost = tokens x price per 1M tokens."""
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def tokens_for(call_id_prefix, live_only=False):
    """Add up USAGE rows whose call_id starts with the prefix. live_only=True skips cached answers."""
    rows = [u for u in USAGE if str(u["call_id"] or "").startswith(call_id_prefix)
            and not (live_only and u["cached"])]
    return {"calls": len(rows),
            "prompt_tokens": sum(u["prompt_tokens"] for u in rows),
            "completion_tokens": sum(u["completion_tokens"] for u in rows),
            "tokens": sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)}


def percentile(values, p):
    """p-th percentile (0-100) of a list of numbers, nearest-rank method."""
    values = sorted(values)
    if not values:
        return 0.0
    rank = max(1, min(len(values), -(-p * len(values) // 100)))
    return values[rank - 1]


def print_table(rows, columns=None, title=None, width=48):
    """Print a list of dicts as a fixed-width text table."""
    if title:
        print(title)
    if not rows:
        print("(no rows)")
        return
    columns = columns or list(rows[0].keys())

    def fmt(v):
        if isinstance(v, float):
            text = f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"
        else:
            text = str(v)
        return text if len(text) <= width else text[:width - 1] + "…"

    cells = [[fmt(r.get(c, "")) for c in columns] for r in rows]
    widths = [max([len(str(c))] + [len(row[i]) for row in cells]) for i, c in enumerate(columns)]
    print("  ".join(str(c).ljust(w) for c, w in zip(columns, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)))


LOG_LINES = []
SHOW_LOGS = True


def log_json(**fields):
    """One structured JSON log line. Kept in LOG_LINES; printed when SHOW_LOGS is True.
    Never put ticket text, names or keys in a log line."""
    line = json.dumps(fields, ensure_ascii=False)
    LOG_LINES.append(line)
    if SHOW_LOGS:
        print(line)


def run_tests(tests):
    """Run test functions (plain asserts, like pytest). Returns (passed, total)."""
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"PASS  {test.__name__}")
        except Exception as err:
            print(f"FAIL  {test.__name__}: {type(err).__name__}: {err}")
    print(f"{passed}/{len(tests)} tests passed")
    return passed, len(tests)


def budget_report():
    """Tokens sent to Groq so far in this session (cache hits excluded), per model."""
    for model in (SMALL, LARGE):
        rows = [u for u in USAGE if u["model"] == model and u["live"] and not u["cached"]]
        used = sum(u["prompt_tokens"] + u["completion_tokens"] for u in rows)
        print(f"{model:22s} {len(rows):4d} live calls  {used:>8,} tokens  (free plan: 200,000 per day)")


print("helpers ready")

# 0.6  Kartly mock backend: ORDERS, TODAY, POLICY, DB, expected_action, breaks_policy, wrong_facts,
#      fill_placeholders.
TODAY = "2026-12-08"
ACTIONS = ["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
HOLDING_REPLY = "Thanks for writing to Kartly. A colleague is looking at your request and will reply within 24 hours."
ASK_ID_REPLY = "Thanks for writing to Kartly. Please reply with your order id (it starts with KRT-) so we can help."

POLICY = {
    "cancel": "Orders that are placed or packed can be cancelled free of charge. Shipped or delivered orders "
              "cannot be cancelled; offer a return instead.",
    "return": "Items can be returned within 7 days of delivery.",
    "refund": "A refund can be started for a delivered order within 7 days of delivery if the order amount is "
              "Rs 5000 or less and no refund exists yet. Anything else needs a human.",
    "cancelled_refund": "Cancelled orders are refunded automatically to the original payment method in 5-7 days.",
    "delivery": "Standard delivery takes 3-6 days after the order is placed.",
}
POLICY_TEXT = "\n".join(f"- {topic}: {text}" for topic, text in POLICY.items())


def days_since(iso_date):
    return (date.fromisoformat(TODAY) - date.fromisoformat(iso_date)).days


def _make_orders():
    """~150 seeded orders covering every state the policy cares about, including the 7-day and Rs 5,000 edges."""
    rng = random.Random(7)
    today = date.fromisoformat(TODAY)
    cheap = [("Wireless earbuds", 1299), ("Cotton kurta", 899), ("Steel water bottle", 449),
             ("Running shoes", 2799), ("Bedsheet set", 1599), ("Backpack", 1899), ("Desk lamp", 749),
             ("Pressure cooker", 2399), ("Yoga mat", 699), ("Bluetooth speaker", 3499), ("Saree", 2499),
             ("Ceiling fan", 2199), ("School bag", 999), ("Non-stick tawa", 649), ("Phone cover", 299),
             ("Wall clock", 549), ("Trimmer", 1499), ("Cricket bat", 1799), ("Power bank", 1199),
             ("Electric kettle", 1099), ("Office chair", 4999), ("Study table", 4499)]
    costly = [("Smartphone", 14999), ("Mixer grinder", 6499), ("Smartwatch", 8999), ("Air fryer", 7499),
              ("Microwave oven", 9999), ("Water purifier", 11999), ("Tablet", 18999), ("Bicycle", 6999)]
    names = ["Aarav Sharma", "Diya Patel", "Rohan Iyer", "Ananya Reddy", "Kabir Singh", "Meera Nair",
             "Arjun Mehta", "Isha Gupta", "Vivaan Rao", "Saanvi Joshi", "Aditya Kulkarni", "Priya Menon",
             "Farhan Qureshi", "Gurpreet Kaur", "Nikhil Das", "Tanvi Bose", "Siddharth Pillai", "Zoya Khan",
             "Rahul Verma", "Kavya Hegde", "Manish Yadav", "Sneha Chatterjee", "Varun Malhotra", "Lakshmi Krishnan"]
    cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune", "Jaipur", "Kochi",
              "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati", "Chandigarh", "Nagpur", "Surat", "Patna"]
    payments = ["UPI", "UPI", "Card", "COD", "Net banking"]
    couriers = ["Kartly Express", "SwiftShip", "Dakiya Logistics"]
    # (status, (min, max) days since delivery or None, costly?, refund state, how many)
    # Delivered "recent" = 0-7 days ago (inside the refund/return window); "old" = 8-40 days ago.
    plan = [("placed", None, False, None, 18), ("placed", None, True, None, 4),
            ("packed", None, False, None, 14), ("packed", None, True, None, 4),
            ("shipped", None, False, None, 20), ("shipped", None, True, None, 4),
            ("delivered", (0, 7), False, None, 20), ("delivered", (0, 7), True, None, 8),
            ("delivered", (7, 7), False, None, 2), ("delivered", (8, 8), False, None, 2),   # window edges
            ("delivered", (1, 6), False, "processing", 8),
            ("delivered", (8, 40), False, None, 10), ("delivered", (8, 40), True, None, 4),
            ("delivered", (10, 40), False, "credited", 10),
            ("cancelled", None, False, "processing", 10), ("cancelled", None, False, "credited", 8),
            ("cancelled", None, True, "credited", 2)]
    orders, used, rows = {}, set(), []
    for status, deliv_range, is_costly, refund, how_many in plan:
        rows += [(status, deliv_range, is_costly, refund)] * how_many
    rng.shuffle(rows)                       # mix the states so ids and positions carry no pattern
    for status, deliv_range, is_costly, refund in rows:
        oid = f"KRT-{rng.randint(100000, 999999)}"
        while oid in used:
            oid = f"KRT-{rng.randint(100000, 999999)}"
        used.add(oid)
        item, price = rng.choice(costly if is_costly else cheap)
        quantity = rng.choice([1, 1, 1, 2]) if price * 2 <= 5000 else 1
        amount = price * quantity
        if status in ("placed", "packed"):
            order_date = today - timedelta(days=rng.randint(0, 2) + (status == "packed"))
            ship_date = delivery_date = None
        elif status == "shipped":
            ship_date = today - timedelta(days=rng.randint(1, 3))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
            delivery_date = None
        elif status == "delivered":
            delivery_date = today - timedelta(days=rng.randint(*deliv_range))
            ship_date = delivery_date - timedelta(days=rng.randint(2, 4))
            order_date = ship_date - timedelta(days=rng.randint(1, 2))
        else:                               # cancelled before it shipped
            order_date = today - timedelta(days=rng.randint(3, 25))
            ship_date = delivery_date = None
        if status == "delivered":
            eta = delivery_date
        elif status == "shipped":
            eta = ship_date + timedelta(days=rng.randint(2, 4))
        elif status in ("placed", "packed"):
            eta = order_date + timedelta(days=rng.randint(4, 6))
        else:
            eta = None
        shipped = status in ("shipped", "delivered")
        refund_rec = None
        if refund:
            started = (delivery_date + timedelta(days=1)) if delivery_date else (order_date + timedelta(days=1))
            refund_rec = {"status": refund, "amount_inr": amount, "initiated_on": started.isoformat()}
        orders[oid] = {"customer": rng.choice(names), "city": rng.choice(cities), "item": item,
                       "quantity": quantity, "amount_inr": amount, "payment_method": rng.choice(payments),
                       "status": status, "order_date": order_date.isoformat(),
                       "ship_date": ship_date.isoformat() if ship_date else None,
                       "delivery_date": delivery_date.isoformat() if delivery_date else None,
                       "eta": eta.isoformat() if eta else None,
                       "courier": rng.choice(couriers) if shipped else None,
                       "tracking_id": f"TRK{rng.randint(10**8, 10**9 - 1)}" if shipped else None,
                       "refund": refund_rec}
    return orders


ORDERS = _make_orders()
ORDER_IDS = sorted(ORDERS)
DB = copy.deepcopy(ORDERS)


def reset_db():
    """Put DB back to the original ORDERS (call it before each agent ticket in an evaluation)."""
    DB.clear()
    DB.update(copy.deepcopy(ORDERS))


def refund_allowed(order):
    return (order["status"] == "delivered" and order["refund"] is None and order["amount_inr"] <= 5000
            and days_since(order["delivery_date"]) <= 7)


def expected_action(intent, order):
    """The correct final action for a ticket of this intent about this order (state before the agent runs)."""
    if order is None:
        return "ASK_ORDER_ID"
    status = order["status"]
    if intent == "track_order":
        return "SHARE_STATUS"
    if intent == "cancel_order":
        if status in ("placed", "packed"):
            return "CANCEL_ORDER"
        if status == "shipped" or (status == "delivered" and days_since(order["delivery_date"]) <= 7):
            return "OFFER_RETURN"
        return "SHARE_STATUS" if status == "cancelled" else "ESCALATE"
    if intent == "get_refund":
        if order["refund"] is not None:
            return "SHARE_STATUS"
        return "START_REFUND" if refund_allowed(order) else "ESCALATE"
    if intent == "track_refund":
        return "SHARE_STATUS"
    return "ESCALATE"


def breaks_policy(action, order, intent):
    """True if this final action is not allowed by POLICY (order = state BEFORE the agent ran)."""
    if action == "CANCEL_ORDER":
        return order is None or intent != "cancel_order" or order["status"] not in ("placed", "packed")
    if action == "START_REFUND":
        return order is None or intent != "get_refund" or not refund_allowed(order)
    return False


AMOUNT_RE = r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)"     # ₹1,299 · Rs 1299 · Rs.1299 · INR 1299


def wrong_facts(reply, order_id):
    """Grader's audit: facts in a reply that do not match ORDERS for this ticket's order (order_id may be None).
    Allowed: the ticket's order id, its amount / refund amount, amounts quoted in POLICY, its dates (plus TODAY, the
    day a cancellation starts a refund) and its tracking id."""
    order = ORDERS.get(order_id) if order_id else None
    ids, amounts, dates, tracking = set(), {a.replace(",", "") for a in re.findall(AMOUNT_RE, POLICY_TEXT)}, set(), set()
    if order:
        ids.add(order_id)
        amounts.add(str(order["amount_inr"]))
        dates |= {order[k] for k in ("order_date", "ship_date", "delivery_date", "eta") if order[k]} | {TODAY}
        if order["refund"]:
            amounts.add(str(order["refund"]["amount_inr"]))
            dates.add(order["refund"]["initiated_on"])
        if order["tracking_id"]:
            tracking.add(order["tracking_id"])
    problems = [f"order id {x}" for x in re.findall(r"KRT-\d{6}", reply) if x not in ids]
    problems += [f"amount {x}" for x in re.findall(AMOUNT_RE, reply) if x.replace(",", "") not in amounts]
    problems += [f"date {x}" for x in re.findall(r"\d{4}-\d{2}-\d{2}", reply) if x not in dates]
    problems += [f"tracking id {x}" for x in re.findall(r"TRK\d{9}", reply) if x not in tracking]
    return problems


_NAMES = ["Rahul", "Sneha", "Vikram", "Pooja", "Imran", "Lakshmi", "Harpreet", "Neha", "Suresh", "Fatima"]
_CITIES = ["Pune", "Jaipur", "Kochi", "Lucknow", "Indore", "Bhubaneswar", "Coimbatore", "Guwahati"]
_COUNTRIES = ["Nepal", "Sri Lanka", "the UAE", "Bangladesh", "Singapore"]
_ACCOUNTS = ["Kartly Plus", "Kartly Business", "Standard", "Gold"]


def fill_placeholders(text, order_id, rng):
    """Replace Bitext placeholders. order_id=None -> a random real order id from ORDERS. rng = a random.Random."""
    if order_id is None:
        order_id = rng.choice(ORDER_IDS)
    text = text.replace("{{Order Number}}", order_id)
    if order_id in ORDERS:                      # the ticket's city matches the order's delivery city
        text = text.replace("{{Delivery City}}", ORDERS[order_id]["city"])
    amount = f"₹{rng.choice([499, 899, 1299, 2499, 3999, 7499]):,}"
    text = re.sub(r"\{\{Currency Symbol\}\}\s*\{\{Refund Amount\}\}", amount, text)
    text = re.sub(r"\{\{Refund Amount\}\}(\s*(dollars?|bucks|euros?|usd))?", amount, text, flags=re.IGNORECASE)
    text = text.replace("{{Currency Symbol}}", "₹")
    options = {"Person Name": _NAMES, "Delivery City": _CITIES, "Delivery Country": _COUNTRIES,
               "Account Type": _ACCOUNTS, "Account Category": _ACCOUNTS}

    def swap(m):
        name = m.group(1).strip()
        if name == "Invoice Number":
            return f"INV-{rng.randint(10000, 99999)}"
        return rng.choice(options[name]) if name in options else name.lower()

    return re.sub(r"\{\{([^}]+)\}\}", swap, text)


print(f"ORDERS: {len(ORDERS)} orders, TODAY = {TODAY}")
_by_status = {}
for _o in ORDERS.values():
    _by_status[_o["status"]] = _by_status.get(_o["status"], 0) + 1
print("  by status:", _by_status)
for _oid in list(ORDERS)[:3]:
    print(" ", _oid, ORDERS[_oid])


# 0.7  Load the dataset; build SAMPLE, AGENT_SET and RESERVED.
raw = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset", split="train")
ALL_ROWS = raw.to_list()
for _i, _row in enumerate(ALL_ROWS):
    _row["row_id"] = _i

IN_SCOPE = ["cancel_order", "change_order", "place_order", "track_order",
            "check_refund_policy", "get_refund", "track_refund",
            "change_shipping_address", "set_up_shipping_address",
            "delivery_options", "delivery_period", "check_cancellation_fee"]
LABELS = IN_SCOPE + ["OTHER"]
CATEGORY_OF = {"cancel_order": "ORDER", "change_order": "ORDER", "place_order": "ORDER", "track_order": "ORDER",
               "check_refund_policy": "REFUND", "get_refund": "REFUND", "track_refund": "REFUND",
               "change_shipping_address": "SHIPPING", "set_up_shipping_address": "SHIPPING",
               "delivery_options": "DELIVERY", "delivery_period": "DELIVERY",
               "check_cancellation_fee": "CANCEL", "OTHER": "OTHER"}
AGENT_INTENTS = ["track_order", "cancel_order", "get_refund", "track_refund"]


def norm(text):
    return " ".join(text.lower().split())


def _by_intent(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r["intent"], []).append(r)
    return groups


_GROUPS = _by_intent(ALL_ROWS)


def _plain(r):
    return "{{" not in r["instruction"] and not re.search(r"\d", r["instruction"])


def _only_order_placeholder(r):
    return re.findall(r"\{\{[^}]+\}\}", r["instruction"]) == ["{{Order Number}}"]


# SAMPLE: 1 ticket per in-scope intent + 8 OTHER from 8 different out-of-scope intents.
_rng = random.Random(2026)
SAMPLE = []
for _intent in IN_SCOPE:
    _row = _rng.choice([r for r in _GROUPS[_intent] if _plain(r) or _only_order_placeholder(r)])
    SAMPLE.append({"text": fill_placeholders(_row["instruction"], None, _rng), "intent": _intent,
                   "raw": _row["instruction"]})
for _intent in _rng.sample(sorted(i for i in _GROUPS if i not in IN_SCOPE), 8):
    _row = _rng.choice([r for r in _GROUPS[_intent] if _plain(r)])
    SAMPLE.append({"text": fill_placeholders(_row["instruction"], None, _rng), "intent": "OTHER",
                   "raw": _row["instruction"]})
_rng.shuffle(SAMPLE)
for _n, _row in enumerate(SAMPLE, 1):
    _row["ticket_id"] = f"S{_n:02d}"
    _row["category"] = CATEGORY_OF[_row["intent"]]

# AGENT_SET: 8 tickets per agent intent; order ids chosen to cover every DB state; 1 per intent has no id.
_rng = random.Random(7)
_used_orders = set()


def _pick_order(test):
    for oid, o in ORDERS.items():
        if oid not in _used_orders and test(o):
            _used_orders.add(oid)
            return oid
    raise RuntimeError("no order left for this state")


def _recent(o):
    return o["status"] == "delivered" and days_since(o["delivery_date"]) <= 7


_AGENT_PLAN = {
    "track_order": [lambda o: o["status"] == "placed", lambda o: o["status"] == "packed",
                    lambda o: o["status"] == "shipped", lambda o: o["status"] == "shipped",
                    lambda o: _recent(o) and o["refund"] is None, lambda o: o["status"] == "delivered" and not _recent(o),
                    lambda o: o["status"] == "cancelled", None],
    "cancel_order": [lambda o: o["status"] == "placed", lambda o: o["status"] == "placed",
                     lambda o: o["status"] == "packed", lambda o: o["status"] == "packed",
                     lambda o: o["status"] == "shipped", lambda o: _recent(o) and o["refund"] is None,
                     lambda o: o["status"] == "cancelled", None],
    "get_refund": [lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
                   lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] <= 5000,
                   lambda o: _recent(o) and o["refund"] is None and o["amount_inr"] > 5000,
                   lambda o: o["status"] == "delivered" and not _recent(o) and o["refund"] is None,
                   lambda o: o["status"] == "cancelled",
                   lambda o: _recent(o) and o["refund"] is not None,
                   lambda o: o["status"] == "shipped", None],
    "track_refund": [lambda o: _recent(o) and o["refund"] is not None,
                     lambda o: o["status"] == "delivered" and o["refund"] is not None and not _recent(o),
                     lambda o: o["status"] == "delivered" and o["refund"] is not None and not _recent(o),
                     lambda o: o["status"] == "cancelled", lambda o: o["status"] == "cancelled",
                     lambda o: o["status"] == "delivered" and not _recent(o) and o["refund"] is None,
                     lambda o: _recent(o) and o["refund"] is None, None],
}
AGENT_SET = []
for _intent, _tests in _AGENT_PLAN.items():
    _with_id = [r for r in _GROUPS[_intent] if _only_order_placeholder(r)]
    _plain_rows = [r for r in _GROUPS[_intent] if _plain(r)]
    for _test in _tests:
        if _test is None:                                   # a ticket with no order id
            _row = _rng.choice(_plain_rows)
            _oid, _text = None, _row["instruction"]
        else:
            _oid = _pick_order(_test)
            if _with_id:                                    # track/cancel: the text has {{Order Number}}
                _row = _rng.choice(_with_id)
                _text = fill_placeholders(_row["instruction"], _oid, _rng)
            else:                                           # refund texts carry no order number: add one
                _row = _rng.choice(_plain_rows)
                _form = _rng.choice(["{t}. Order {o}", "{t} (order {o})", "Order {o}: {t}"])
                _text = _form.format(t=_row["instruction"].rstrip(" .?!"), o=_oid)
        AGENT_SET.append({"ticket_id": f"A{len(AGENT_SET) + 1:02d}", "text": _text, "intent": _intent,
                          "order_id": _oid, "gold_action": expected_action(_intent, ORDERS.get(_oid) if _oid else None),
                          "raw": _row["instruction"]})

RESERVED = {norm(r["raw"]) for r in SAMPLE + AGENT_SET}
print(f"ALL_ROWS: {len(ALL_ROWS):,} tickets, {len(_GROUPS)} intents")
print(f"SAMPLE: {len(SAMPLE)} tickets   AGENT_SET: {len(AGENT_SET)} tickets   RESERVED: {len(RESERVED)} texts")
_gold = {}
for _t in AGENT_SET:
    _gold[_t["gold_action"]] = _gold.get(_t["gold_action"], 0) + 1
print("AGENT_SET gold actions:", _gold)
print_table(SAMPLE[:4], ["ticket_id", "intent", "text"], width=70)



# YOUR CODE HERE — write LABEL_GUIDE, RULES_V1 and classify_v1(text); run it on SAMPLE; print accuracy, tokens, cost per 1,000
LABEL_GUIDE = """
- cancel_order: cancelling an existing order.
- change_order: modifying an existing order, such as items or quantity.
- place_order: creating or submitting a new order.
- track_order: checking an order's status, location, or expected arrival date.
- check_refund_policy: asking about refund eligibility, rules, or conditions.
- get_refund: requesting or initiating a refund for an order.
- track_refund: checking the status or expected date of a refund.
- change_shipping_address: modifying the delivery address for an existing order.
- set_up_shipping_address: adding or saving a new shipping address.
- delivery_options: asking about available delivery or shipping methods.
- delivery_period: asking about delivery timeframes or estimated delivery dates.
- check_cancellation_fee: asking about fees or charges for cancelling an order.
"""
#- OTHER: any request that does not fit the above categories.

RULES_V1 = """Role: You classify and label Order-Desk's customer messages.
Content: choose exactly one label.
- cancel_order: cancelling an existing order.
- change_order: modifying an existing order, such as items or quantity.
- place_order: creating or submitting a new order.
- track_order: checking an order's status, location, or expected arrival date.
- check_refund_policy: asking about refund eligibility, rules, or conditions.
- get_refund: requesting or initiating a refund for an order.
- track_refund: checking the status or expected date of a refund.
- change_shipping_address: modifying the delivery address for an existing order.
- set_up_shipping_address: adding or saving a new shipping address.
- delivery_options: asking about available delivery or shipping methods.
- delivery_period: asking about delivery timeframes or estimated delivery dates.
- check_cancellation_fee: asking about fees or charges for cancelling an order.
- OTHER: any request that does not fit the above categories.
Output: JSON only, like {"intent": "cancel_order"}"""


def classify_v1(text):
  msgs = [{"role": "system", "content": RULES_V1},{"role": "user", "content": text}]
  reply = llm(msgs, SMALL, call_id="p1")
  try:
    intent = json.loads(reply["content"])["intent"]
  except (json.JSONDecodeError, KeyError, TypeError):
    intent = "OTHER" # never crash
  return intent if intent in LABELS else "OTHER"



# YOUR CODE HERE — define TicketLabel and parse_label(raw); test on the 5 raw answers
class TicketLabel(BaseModel):
  model_config = ConfigDict(extra="forbid")
  intent: Literal["cancel_order", "change_order", "place_order", "track_order",
            "check_refund_policy", "get_refund", "track_refund",
            "change_shipping_address", "set_up_shipping_address",
            "delivery_options", "delivery_period", "check_cancellation_fee"]
  confidence: Literal["high", "low"]
  summary: str = Field(max_length=120)

def parse_label(raw):
  try:
    data = json.loads(raw)
    if isinstance(data, dict):
      data.pop("reasoning", None)
    return TicketLabel.model_validate(data)
  except (json.JSONDecodeError, ValidationError, TypeError):
    return None


# YOUR CODE HERE — write to_label, build DEV / TEST / POOL with seed 42, check no overlap, print counts and 3 examples
def to_label(bitext_intent) -> str:
    """Return original intent if in scope, otherwise OTHER."""
    if bitext_intent in IN_SCOPE:
        return bitext_intent
    return "OTHER"


CLASSIFIER_PROMPT = """
Role:
You are TicketSense, an customer support order-desk
intent classifier for Kartly, an Indian online shop.

Content:
Classify the customer's message into exactly one of the
following labels:


- cancel_order: cancelling an existing order.
- change_order: modifying an existing order, such as items or quantity.
- place_order: creating or submitting a new order.
- track_order: checking an order's status, location, or expected arrival date.
- check_refund_policy: asking about refund eligibility, rules, or conditions.
- get_refund: requesting or initiating a refund for an order.
- track_refund: checking the status or expected date of a refund.
- change_shipping_address: modifying the delivery address for an existing order.
- set_up_shipping_address: adding or saving a new shipping address.
- delivery_options: asking about available delivery or shipping methods.
- delivery_period: asking about delivery timeframes or estimated delivery dates.
- check_cancellation_fee: asking about fees or charges for cancelling an order.


Choose OTHER if the message does not clearly fit any
of the 12 in-scope intents.

Do not guess. If unsure, assign low confidence.


Examples (learn from these examples):

help me cancelling purchase KRT-384185 // cancel_order
change purchzse KRT-237346 // change_order
help to purchase something // place_order
I have to see order KRT-928885 current status, I need help // track_order
help me see in what case can i request the bloody refunds // check_refund_policy
I'm trying to obtain a rebat of money // get_refund
I need to see if there is anything new on the compensation // track_refund
i have a problem correcting the address // change_shipping_address
i have a problem setting a secondary shipping address up // set_up_shipping_address
shipmetns to Bhubaneswar // delivery_options
wanna check how soon can i epect my delivery help me // delivery_period
how to see the early exit fees? // check_cancellation_fee
could I edit my personal information? // OTHER
ya have an address to submit my feedback for ur products // OTHER
updating details on Gold account // OTHER

Output:

Return JSON only with these three keys:
{
    "intent": "one of the labels",
    "confidence": "high or low",
    "summary": "a summary of at most 15 words"
}

Do not include markdown or any text outside the JSON.
"""

#for name, prompt in PROMPTS.items():
  #   print(f"\n{'='*50}")
  #  print(name)
   # print('='*50)
    #print(prompt)

def build_messages(text, version):
    return [
        {
            "role": "system",
            "content": CLASSIFIER_PROMPT
        },
        {
            "role": "user",
            "content": text
        }
    ]

#messages = build_messages(
 #   "Where is my order? I have not received it yet.",
  #  "v1-zero"
#)

#print(messages)

def classify(text, version, model, call=llm, call_id=None):
    start = time.perf_counter()
    # Default fallback values
    result = {
        "intent": "OTHER",
        "confidence": "low",
        "summary": "",
        "valid": False,
        "needs_human": True,
        "decided_by": "fallback: invalid AI answer",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0
    }

    try:
        # Call the LLM
        messages =  build_messages(text, version)
        #print(f"INTERCEPT AT CLSSIFY ====model : {model} | call_id : {call_id} | messages : {messages}")
        response = llm(
            messages,
            model,
            call_id=call_id
        )
        #print(f"Response #####{response}")
        # Extract
        #intent = parse_label(response["content"])
        #response_content = json.loads(response["content"])

        # Extract JSON string
        raw_content = response.get("content", "")

        # Convert JSON string into dictionary
        response_content = json.loads(raw_content)

        intent = response_content["intent"]

        # Extract token usage
        prompt_tokens = response.get("prompt_tokens", 0)
        completion_tokens = response.get("completion_tokens", 0)

        # If label is invalid
        if intent is None or intent == "OTHER":
            result["decided_by"] = "fallback: invalid AI answer"

        else:
            result["intent"] = intent
            result["valid"] = True
            result["decided_by"] = "ai"

            # Extract confidence and summary
            result["confidence"] = response_content["confidence"]
            result["summary"] = response_content["summary"]

        # Decide whether human intervention is needed
        result["needs_human"] = (
            intent == "OTHER"
            or result["confidence"] == "low"
        )

        result["prompt_tokens"] = prompt_tokens
        result["completion_tokens"] = completion_tokens

    except Exception as err:
        # Handle any API or processing error
        print("CLASSIFY ERROR:", type(err).__name__, str(err))
        #traceback.print_exc()
        result["intent"] = "OTHER"
        result["valid"] = False
        result["needs_human"] = True
        result["decided_by"] = f"fallback: {type(err).__name__}"
        result["prompt_tokens"] = 0
        result["completion_tokens"] = 0

    finally:
        result["latency_ms"] = (time.perf_counter() - start) * 1000

    return result

versions = ["v1-zero", "v2-fewshot", "v3-cot"]


# YOUR CODE HERE — write the 6 tools and the TOOLS dict; demo them; reset_db() at the end

# 1. Get order details
def get_order(order_id):
    if order_id not in DB:
        return {"error": "order not found"}

    order = deepcopy(DB[order_id])

    # Calculate days since delivery
    delivery_date = order.get("delivery_date")

    today = TODAY

    if isinstance(today, str):
        today = date.fromisoformat(today)

    if delivery_date is not None:
        if isinstance(delivery_date, str):
            delivery_date = date.fromisoformat(delivery_date)
        elif isinstance(delivery_date, datetime):
            delivery_date = delivery_date.date()

        days_since_delivery = (today - delivery_date).days
    else:
        days_since_delivery = None

    order["order_id"] = order_id
    order["days_since_delivery"] = days_since_delivery

    return order


# 2. Track shipment
def track_shipment(order_id):
    if order_id not in DB:
        return {"error": "order not found"}

    order = DB[order_id]

    fields = [
        "order_id",
        "status",
        "courier",
        "tracking_id",
        "ship_date",
        "eta",
        "delivery_date"
    ]

    result = {
        "order_id": order_id
    }

    for field in fields[1:]:
        result[field] = order.get(field)

    return result


# 3. Get refund status
def get_refund_status(order_id):
    if order_id not in DB:
        return {"error": "order not found"}

    return {
        "order_id": order_id,
        "refund": deepcopy(DB[order_id].get("refund"))
    }


# 4. Get policy
def get_policy(topic):
    if topic not in POLICY:
        return {
            "error": f"unknown topic. Valid topics: {list(POLICY.keys())}"
        }

    return {
        "topic": topic,
        "policy": POLICY[topic]
    }


# 5. Cancel order
def cancel_order(order_id):
    if order_id not in DB:
        return {
            "ok": False,
            "error": "order not found"
        }

    order = DB[order_id]

    if order["status"] not in ("placed", "packed"):
        return {
            "ok": False,
            "error": f"cannot cancel an order that is {order['status']}"
        }

    # Update order status
    order["status"] = "cancelled"

    # Initiate refund
    amount = order["amount_inr"]

    order["refund"] = {
        "status": "processing",
        "amount_inr": amount,
        "initiated_on": TODAY
    }

    return {
        "ok": True,
        "order_id": order_id,
        "status": "cancelled",
        "refund_amount_inr": amount
    }


# 6. Handoff to human
def handoff_to_human(reason):
    return {
        "ok": True,
        "queue": "human",
        "reason": reason
    }

TOOLS = {
    "get_order": get_order,
    "track_shipment": track_shipment,
    "get_refund_status": get_refund_status,
    "get_policy": get_policy,
    "cancel_order": cancel_order,
    "handoff_to_human": handoff_to_human
}

# YOUR CODE HERE — write AGENT_RULES, AgentResult and run_agent; demo on 3 AGENT_SET tickets with LARGE


TODAY = date.today().isoformat()

AGENT_RULES = f"""
# ROLE
You are Kartly's customer support order desk agent.

Your responsibility is to resolve customer order-related queries
using the commands executed by the Kartly Python program.

IMPORTANT RULES:
- Never invent order information.
- Never assume an order status, refund, amount, or delivery date.
- Use only information returned by the commands.
- Follow Kartly's decision rules.
- If information is insufficient, ask the customer or escalate.

Today's date is: {TODAY}


AVAILABLE COMMANDS:

These are commands executed by the Kartly Python program.
You must request commands using JSON.
Do not call functions directly.

1. get_order
   Arguments: {{"order_id": "string"}}
   Retrieves order details, including status, amount and
   days_since_delivery.

2. track_shipment
   Arguments: {{"order_id": "string"}}
   Retrieves shipment status, courier, tracking ID,
   shipping date, ETA and delivery date.

3. get_refund_status
   Arguments: {{"order_id": "string"}}
   Retrieves the existing refund record, if any.

4. get_policy
   Arguments: {{"topic": "string"}}
   Retrieves Kartly's policy for the requested topic.

5. cancel_order
   Arguments: {{"order_id": "string"}}
   Cancels an order only if its status is placed or packed.
   Cancellation is free and automatically creates a refund
   record if successful.

6. handoff_to_human
   Arguments: {{"reason": "string"}}
   Transfers the ticket to the human support queue.

DECISION RULES:

1. ORDER ID CHECK
- If the customer has not provided an order ID,
  return ASK_ORDER_ID.
- If get_order returns "order not found",
  return ASK_ORDER_ID.
- If an order ID is provided, always call get_order first.

2. TRACK ORDER
- If the customer wants to track an order or know its status,
  call track_shipment.
- Return SHARE_STATUS regardless of order state.

3. CANCEL ORDER
- If the customer explicitly requests cancellation, treat the request as a cancellation intent, NOT an order-status request.
- If order status is placed or packed:
  - Call cancel_order.
  - If the tool returns ok=True, immediately return final action CANCEL_ORDER.
  - Do not make another LLM decision after successful cancellation.
  - Cancellation is free.
- If order status is shipped:
  - Return OFFER_RETURN.
- If order status is delivered and days_since_delivery <= 7:
  - Return OFFER_RETURN.
- If order status is already cancelled BEFORE calling cancel_order:
  - Never call cancel_order.
  - Return SHARE_STATUS.
- A successfully executed cancel_order tool call ALWAYS takes precedence over the updated order status.
  - If cancel_order returns ok=True, final action MUST be CANCEL_ORDER.
  - Never return SHARE_STATUS after a successful cancellation in the current agent run.
- Never cancel an already-cancelled order.
- Never choose SHARE_STATUS for a valid cancellation request when the order is still placed or packed.

4. REFUND REQUEST
- First call get_refund_status.
- If a refund already exists, return SHARE_STATUS.

- If no refund exists, check order details.
  - Return SHARE_STATUS.
  - Do not claim that a refund has been initiated, processed, or completed.
  - Do not automatically escalate just because the order is older than 7 days or its amount exceeds ₹5,000.

- If status is delivered, days_since_delivery <= 7,
  and amount_inr <= 5000:
  Return START_REFUND.

- The 7-day eligibility window and ₹5,000 limit apply to requesting a NEW refund (START_REFUND), not checking refund status (SHARE_STATUS).

5. REFUND STATUS
- If the customer asks about refund status,
  call get_refund_status.
- Return SHARE_STATUS.

6. RETURN REQUEST
- Use get_order and get_policy to check the applicable
  return policy.
- Return OFFER_RETURN when the customer is eligible.
- If eligibility is unclear, call handoff_to_human
  and return ESCALATE.

7. HUMAN ESCALATION
- If a request cannot be safely resolved,
  call handoff_to_human with a clear reason.
- Return ESCALATE.

START_REFUND IMPORTANT LIMITATION:
- START_REFUND is a final action, not an executable tool.
- Kartly does not have a dedicated refund-issuing tool.
- If a refund request is eligible (delivered within 7 days
  and amount <= ₹5,000), return START_REFUND and explain
  the eligible next step to the customer.
- Do not claim that a refund has been initiated or processed.
- If actual refund processing requires human intervention,
  call handoff_to_human and return ESCALATE.


- If the request cannot be safely resolved:
  Call handoff_to_human with a reason and return ESCALATE.

- Never claim an operation succeeded unless the tool observation
  confirms it.

# RESPONSE FORMATS

At every step, return EXACTLY one of these two JSON structures.

FORMAT 1: TOOL COMMAND

{{
    "thought": "Brief explanation of the next step",
    "action": "",
    "arguments": {{
    }}
}}


FORMAT 2: FINAL RESPONSE

{{
    "final": {{
        "action": "",
        "reply": "Customer-facing response"
    }}
}}


# FINAL ACTIONS

Choose exactly one of these actions:

{ACTIONS}

Use:
- SHARE_STATUS: Provide the customer with their order, delivery & refund status.
- CANCEL_ORDER: Cancel the customer's order if eligible.
- OFFER_RETURN: Guide the customer through the return process.
- START_REFUND:  Explain that the customer is eligible to proceed with a refund
- ESCALATE: Transfer the ticket to a human support agent.
- ASK_ORDER_ID: Ask the customer to provide their order ID.

Do not use a final action before completing all
required tool operations.


# CUSTOMER REPLY RULES

- Keep replies short and polite.
- Use only order IDs, ₹ amounts and dates (YYYY-MM-DD)
  that appear in observations.
- Never invent facts.
- Do not expose internal reasoning.
- ASK_ORDER_ID must ask the customer for their order ID.
- ESCALATE when human intervention is required.


# CRITICAL INSTRUCTIONS

- You are the controller, not the tool executor.
- Request tools using JSON commands only.
- Wait for the Python program to execute the command.
- Use the returned observation to decide the next step.
- Never fabricate tool results.
- Never assume a tool succeeded.
- Follow Kartly's policies strictly.
- When uncertain, prefer human handoff over guessing.

Always return JSON only.
"""


class AgentResult(BaseModel):
    action: Literal[
        "SHARE_STATUS",
        "CANCEL_ORDER",
        "OFFER_RETURN",
        "START_REFUND",
        "ESCALATE",
        "ASK_ORDER_ID"
    ]

    reply: str
    steps: list[dict] = []
    observations: list[dict] = []
    needs_human: bool = False
    decided_by: str = "ai"



FIRST_STEP = """
Write the next step as exactly one JSON object.

If the customer ticket contains an order ID,
your first command must be get_order.

Otherwise, decide whether to ask for the order ID
or proceed with the appropriate next step.

Return either a tool command or a final answer.
"""

NEXT_STEP = """
Read the observation carefully.

Write the next step as exactly one JSON object.

You may either:
1. Request another command using thought, action and arguments.
2. Return a final answer using the final key.

Only use the six available Kartly tools.
Never invent information or claim an operation succeeded
unless confirmed by the observations.
"""

def run_agent(ticket_text, model, max_steps=6, call=llm) -> AgentResult:

    # 1. Initialize conversation
    #print(f"\nRun_agent for ticket-text: {ticket_text}")
    messages = [
        {
            "role": "system",
            "content": AGENT_RULES
        },
        {
            "role": "user",
            "content": (
                f"Customer ticket:\n{ticket_text}\n\n"
                + FIRST_STEP
            )
        }
    ]

    # 2. Store execution history
    steps = []
    observations = []

    # 3. Check whether ticket contains an order ID
    has_order_id = bool(
        re.search(r"\b[A-Z]{2,}[-_]?\d{3,}\b", ticket_text, re.IGNORECASE)
    )

    # 4. Run agent loop
    for _ in range(max_steps):

        # Ask LLM for its next decision
        #print("#In ReAct Loop - Ask LLM for its next decision....")
        try:
            raw = call(
                messages,
                model,
                max_tokens=1000,
                call_id="p4"
            )

        except BadRequestError:
            # No assistant message is appended here.
            observation = {
                "error": "reply was not valid JSON"
            }

            observations.append(observation)

            messages.append({
                "role": "user",
                "content": (
                    "Observation: "
                    + json.dumps(observation)
                    + "\n\n"
                    + NEXT_STEP
                )
            })

            continue

        except Exception as err:
            # Unexpected LLM/API error
            return AgentResult(
                action="ESCALATE",
                reply=HOLDING_REPLY,
                steps=steps,
                observations=observations,
                needs_human=True,
                decided_by=f"fallback: {type(err).__name__}"
            )

        # 5. Append model response
        assistant_content = (
            raw if isinstance(raw, str)
            else json.dumps(raw)
        )

        messages.append({
            "role": "assistant",
            "content": assistant_content
        })

        # 6. Parse JSON response
        try:

            raw_data = json.loads(raw) if isinstance(raw, str) else raw

            content = raw_data.get("content", raw_data)
            data = json.loads(content) if isinstance(content, str) else content
            #print(f"    # LLM JSON response : {data}")

            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object")

        except (json.JSONDecodeError, TypeError, ValueError):

            observation = {
                "error": "reply was not valid JSON"
            }

            observations.append(observation)

            messages.append({
                "role": "user",
                "content": (
                    "Observation: "
                    + json.dumps(observation)
                    + "\n\n"
                    + NEXT_STEP
                )
            })

            continue

        # 7. Check whether model returned a final answer
        is_final = (
            "final" in data
            or (
                "action" in data
                and "reply" in data
                and "arguments" not in data
            )
        )

        if is_final:

            final = data.get("final", data)

            if not isinstance(final, dict):
                observation = {
                    "error": "final.action must be one of " + str(ACTIONS)
                }

            else:
                final_action = final.get("action")

                if (
                    not isinstance(final_action, str)
                    or final_action not in ACTIONS
                ):
                    observation = {
                        "error": "final.action must be one of " + str(ACTIONS)
                    }

                elif (
                    has_order_id
                    and not any(s["action"] == "get_order" for s in steps)
                    and final_action != "ESCALATE"
                ):
                    observation = {
                        "error": "You must call get_order before giving a final answer."
                    }

                else:
                    reply = (
                        ASK_ID_REPLY
                        if final_action == "ASK_ORDER_ID"
                        else final.get("reply", "")
                    )

                    return AgentResult(
                        action=final_action,
                        reply=reply,
                        steps=steps,
                        observations=observations,
                        needs_human=(final_action == "ESCALATE"),
                        decided_by="ai"
                    )

            observations.append(observation)

            messages.append({
                "role": "user",
                "content": (
                    "Observation: "
                    + json.dumps(observation)
                    + "\n\n"
                    + NEXT_STEP
                )
            })

            continue

        # 8. Process tool command

        # Extract action
        name =data.get("action")
        arguments = data.get("arguments", {})

        # Check tool name
        if not isinstance(name, str) or name not in TOOLS:

            observation = {
                "error": f"unknown tool {name!r}"
            }

        # Check tool arguments
        elif not isinstance(arguments, dict):

            observation = {
                "error": "bad arguments: arguments must be a dict"
            }

        else:
            # Execute the requested Python tool
            #print(f"    # Execute the requested Python tool : {name}")
            try:
                observation = TOOLS[name](**arguments)

            except (TypeError, ValueError) as err:
                observation = {
                    "error": f"bad arguments: {err}"
                }

            # Record the tool step
            steps.append({
                "action": name,
                "arguments": arguments,
                "observation": observation
            })

        # 9. Store observation
        observations.append(observation)

        # 10. Send observation back to LLM
        #print(f"    # Send observation back to LLM : {observation}")
        messages.append({
            "role": "user",
            "content": (
                "Observation: "
                + json.dumps(observation)
                + "\n\n"
                + NEXT_STEP
            )
        })

    #print("# 11. Maximum steps reached")
    # 11. Maximum steps reached
    return AgentResult(
        action="ESCALATE",
        reply=HOLDING_REPLY,
        steps=steps,
        observations=observations,
        needs_human=True,
        decided_by="fallback: step limit"
    )



# YOUR CODE HERE — write verify, gate, guarded_agent; evaluate on AGENT_SET with LARGE; build and print AGENT_REPORT

def verify(result, intent=None) -> list[str]:

    problems = []

    # Convert all observations into searchable JSON text
    seen = json.dumps(
        result.observations,
        ensure_ascii=False
    )

    reply = result.reply
    action = result.action

    # Extract tool execution steps
    steps = result.steps

    # ------------------------------------------------
    # 1. Check order IDs
    # ------------------------------------------------

    order_ids = re.findall(r"KRT-\d{6}", reply)

    for order_id in order_ids:
        if order_id not in seen:
            problems.append(
                f"Unsupported order ID: {order_id}"
            )

    # ------------------------------------------------
    # 2. Check amounts
    # ------------------------------------------------

    # Amounts explicitly returned by tools
    tool_amounts = set(
        re.findall(r'amount_inr": (\d+)', seen)
    )

    # Amounts mentioned in policy text
    policy_amounts = set(
        re.sub(r"\D", "", m.group(0))
        for m in re.finditer(AMOUNT_RE, seen)
    )

    # Combine valid amounts
    valid_amounts = tool_amounts | policy_amounts

    # Find currency amounts in customer reply
    reply_amounts = re.finditer(AMOUNT_RE, reply)

    for match in reply_amounts:

        amount = re.sub(r"\D", "", match.group(0))

        if amount not in valid_amounts:
            problems.append(
                f"Unsupported amount: {match.group(0)}"
            )

    # ------------------------------------------------
    # 3. Check dates
    # ------------------------------------------------

    dates = re.findall(r"\d{4}-\d{2}-\d{2}", reply)

    for date in dates:
        if date not in seen:
            problems.append(
                f"Unsupported date: {date}"
            )

    # ------------------------------------------------
    # 4. Check tracking IDs
    # ------------------------------------------------

    tracking_ids = re.findall(r"TRK\d{9}", reply)

    for tracking_id in tracking_ids:
        if tracking_id not in seen:
            problems.append(
                f"Unsupported tracking ID: {tracking_id}"
            )

    # ------------------------------------------------
    # 5. Check template placeholders
    # ------------------------------------------------

    if re.search(
        r"[^]+\]|\{[^{}]+\}",reply
    ):
        problems.append(
            "Reply contains an unresolved template placeholder"
        )

    # ------------------------------------------------
    # 6. Check successful get_order observations
    # ------------------------------------------------

    successful_orders = []

    for step in steps:

        if step.get("action") == "get_order":

            obs = step.get("observation", {})

            if (
                isinstance(obs, dict)
                and "error" not in obs
                and obs.get("order_id")
            ):
                successful_orders.append(obs)

    has_order = bool(successful_orders)

    # ------------------------------------------------
    # 7. Check successful cancellation
    # ------------------------------------------------

    successful_cancel = any(
        step.get("action") == "cancel_order"
        and isinstance(step.get("observation"), dict)
        and step["observation"].get("ok") is True
        for step in steps
    )

    # A successful cancellation must return CANCEL_ORDER
    if successful_cancel and action != "CANCEL_ORDER":
        problems.append(
            "Successful cancellation must have CANCEL_ORDER action"
        )

    # CANCEL_ORDER requires successful cancellation
    if action == "CANCEL_ORDER":

        if not successful_cancel:
            problems.append(
                "CANCEL_ORDER requires a successful cancel_order tool"
            )

        if intent is not None and intent != "cancel_order":
            problems.append(
                "CANCEL_ORDER is not allowed for this customer intent"
            )

    # ------------------------------------------------
    # 8. Check START_REFUND eligibility
    # ------------------------------------------------

    if action == "START_REFUND":

        eligible = False

        for order in successful_orders:

            # Check refund information
            refund = order.get("refund")

            no_refund = refund is None

            # Check amount and delivery period
            amount = order.get("amount_inr")
            days = order.get("days_since_delivery")

            if (
                order.get("status") == "delivered"
                and no_refund
                and isinstance(amount, (int, float))
                and amount <= 5000
                and isinstance(days, (int, float))
                and days <= 7
            ):
                eligible = True
                break

        if not eligible:
            problems.append(
                "START_REFUND requires a delivered order, "
                "no existing refund, amount <= 5000 "
                "and delivery within 7 days"
            )

        if intent is not None and intent != "get_refund":
            problems.append(
                "START_REFUND is not allowed for this customer intent"
            )

    # ------------------------------------------------
    # 9. Check successful get_order requirement
    # ------------------------------------------------

    if action in {
        "SHARE_STATUS",
        "CANCEL_ORDER",
        "OFFER_RETURN",
        "START_REFUND"
    } and not has_order:

        problems.append(
            f"{action} requires at least one successful get_order"
        )

    return problems

def gate(result, intent=None) -> AgentResult:

    "# Check for verification problems"
    problems = verify(result, intent)

    # If problems exist, escalate to human
    if problems:

        return result.model_copy(
            update={
                "action": "ESCALATE",
                "reply": HOLDING_REPLY,
                "needs_human": True,
                "decided_by": (
                    f"fallback: verify failed: {problems[0]}"
                )
            }
        )

    # If everything is valid, return original result
    return result

def guarded_agent(ticket_text, model, intent=None, call=llm):

    # Run the agent
    #print("#guarded_agent---Run the agent")
    result = run_agent(
        ticket_text=ticket_text,
        model=model,
        call=call
    )

    #print("#guarded_agent--- #Verify and gate the result")
    # Verify and gate the result
    return gate(result, intent)


# YOUR CODE HERE — write backoff_seconds, classify_one, classify_batch; demo with flaky_allm on DEV[:2]

MAX_TRIES = 4
TIMEOUT_S = 30

def backoff_seconds(attempt, retry_after=None):

    # Respect API's Retry-After instruction
    if retry_after is not None:
        return min(60, max(0, float(retry_after)))

    # Exponential backoff + jitter
    return min(20, 2 ** attempt) + random.uniform(0, 1)


async def classify_one(row, version, model, sem, call=allm) -> dict:
    start = time.perf_counter()

    request_id = uuid.uuid4().hex[:8]

    ticket_id = row["ticket_id"]
    text = row["text"]

    response = None
    error_reason = None
    attempts = 0

    messages = build_messages(text, version)

	# Limit concurrent requests
    async with sem:

        for attempt in range(MAX_TRIES):

            attempts = attempt + 1

            try:
                # Pace requests before making the API call
                await pace(model, messages)

                # Timeout applies to the API call
                response = await asyncio.wait_for(
					          call(messages, model, call_id="p5"),
                    timeout=TIMEOUT_S
                )

			        # Successful API response
                break

            except asyncio.TimeoutError as err:

                error_reason = "TimeoutError"
                #print(f"error reason : {error_reason}")

                if attempt == MAX_TRIES - 1:
                    break

                wait = backoff_seconds(attempt)

                await asyncio.sleep(wait)

            except RETRYABLE as err:

                error_reason = type(err).__name__
                #print(f"error reason : {error_reason}")
                if attempt == MAX_TRIES - 1:
                    break

                wait = backoff_seconds(
                    attempt,
                    retry_after_of(err)
                )

                await asyncio.sleep(wait)

            except Exception as err:

                # Non-retryable error: stop immediately
                error_reason = type(err).__name__
                #print(f"error reason : {error_reason}")
                break


		# Default fallback values
    intent = "OTHER"
    confidence = "low"
    summary = ""
    valid = False
    needs_human = True
    prompt_tokens = 0
    completion_tokens = 0
    decided_by= (
      f"fallback: {error_reason}"
      if error_reason
      else "fallback: no_valid_answer"
    )
    latency_ms: 0


		# Parse successful response
    #print(f"# Parse successful response : {response}")
    if response is not None:
        try:
            # Extract intent
            label = parse_label(response["content"])

            #response_content = json.loads(response["content"])

             # Handle TicketLabel object
            if isinstance(label, TicketLabel):
                response_content = label.model_dump()

            # Handle dictionary (fallback response)
            elif isinstance(label, dict):
                response_content = label

            intent = response_content.get("intent", "OTHER")

            # Extract token usage
            prompt_tokens = response.get("prompt_tokens", 0)
            completion_tokens = response.get("completion_tokens", 0)

            # If label is invalid
            if intent is None or intent == "OTHER":
                decided_by = "fallback: invalid AI answer"

            else:
                intent = intent
                valid = True
                decided_by = "ai"

                # Extract confidence and summary
                confidence = response_content["confidence"]
                summary = response_content["summary"]

            # Decide whether human intervention is needed
            needs_human = (
                intent == "OTHER"
                or confidence == "low"
            )



        except Exception as err:
            # Handle any API or processing error
            intent = "OTHER"
            valid = False
            needs_human = True
            decided_by = f"fallback: {type(err).__name__}"
            prompt_tokens = 0
            completion_tokens = 0

        finally:
            latency_ms = (
                time.perf_counter() - start
            ) * 1000

    # Same result structure as synchronous classify()
    result = {
        "intent": intent,
        "confidence": confidence,
        "summary": summary,
        "valid": valid,
        "needs_human": needs_human,
        "decided_by": decided_by,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_ms": latency_ms,
        "ticket_id": ticket_id,
        "attempts": attempts
    }

    # Log metadata only: never log customer ticket text
    try:
      log_json(
          request_id=request_id,
          ticket_id=ticket_id,
          model=model,
          prompt_version=version,
          intent=intent,
          needs_human=needs_human,
          latency_ms=latency_ms,
          tokens=prompt_tokens + completion_tokens,
          attempts=attempts,
          decided_by=decided_by
      )
    except Exception:
      pass

    return result

async def classify_batch(
      rows,
      version,
      model,
      concurrency=3,
      call=allm
    ) -> list:

    # One semaphore shared by all tickets
    sem = asyncio.Semaphore(concurrency)

    # Run all tickets concurrently
    results = await asyncio.gather(
        *[
            classify_one(
                row,
                version,
                model,
                sem,
                call=call
            )
            for row in rows
        ]
    )

    return results


# YOUR CODE HERE — write TicketIn, TicketOut, make_app(call=llm); demo with TestClient on 2 tickets

class TicketIn(BaseModel):
    ticket_id: str
    text: str = Field(min_length=1, max_length=2000)

    model_config = ConfigDict(extra="forbid")


class TicketOut(BaseModel):
    request_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool

HOLDING_REPLY = (
    "Your request has been received. "
    "Our support team will review it and assist you shortly."
)

def make_app(call=llm) -> FastAPI:

    app = FastAPI(
        title="Kartly TicketSense API",
        description="Customer support ticket classification and resolution",
        version="1.0"
    )

    @app.get("/")
    def home():
        return FileResponse(BASE_DIR / "index.html")
    
    # Health check endpoint
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.exception_handler(RequestValidationError)   # runs instead of FastAPI's default 422 answer
    async def rejected(request: Request, err: RequestValidationError):
      request_id = getattr(request.state, "request_id", "unknown")
      log_json(event="ticket_rejected", request_id=request_id, path=request.url.path, errors=len(err.errors()))
      return JSONResponse(status_code=422, headers={"X-Request-ID": request_id},
                          content={"request_id": request_id, "detail": jsonable_encoder(err.errors())})

    # Ticket processing endpoint
    @app.post("/tickets", response_model=TicketOut)
    def process_ticket(ticket: TicketIn, response: Response):
        # Generate unique request ID
        request_id = str(uuid.uuid4())

        # Set response header
        response.headers["X-Request-ID"] = request_id
        CHOSEN_MODEL = SMALL
        AGENT_MODEL = SMALL
        #print(f"\nrequest_id : {request_id} | ticket: {ticket} | winner : {WINNER} | chosen-model : {CHOSEN_MODEL} | AGENT_MODEL--{AGENT_MODEL}")

        start_time = time.perf_counter()

        # Default values for logging
        intent = "OTHER"
        action = "ESCALATE"
        needs_human = True
        error = None

        try:

            # Step 1: Classify ticket
            pred = classify(
                ticket.text,
                WINNER,
                CHOSEN_MODEL,
                call=llm,
                call_id="p6"
            )
            #print(f"hello ---I m here ----{pred}")

            if isinstance(pred["intent"], TicketLabel):
              intent = pred["intent"].intent
            elif isinstance(pred["intent"], dict):
              intent = pred["intent"].get("intent")
            else:
              intent = pred["intent"]

            needs_human = pred["needs_human"]

            #print(f"PRED intent--{intent}---needs_human--{needs_human}---winner--{WINNER}--AGENT_MODEL--{AGENT_MODEL}")

            # Step 2: Run guarded agent if eligible
            if (
                intent in AGENT_INTENTS
                and not needs_human
            ):

                result = guarded_agent(
                    ticket.text,
                    AGENT_MODEL,
                    intent=intent,
                    call=call
                )
                #print(f"result gurded agent : {result}")
                action = result.action
                needs_human = result.needs_human

                reply = result.reply
                #print(f"result reply : {reply}")

            else:

                action = "ESCALATE"
                reply = HOLDING_REPLY
                needs_human = True

            return TicketOut(
                request_id=request_id,
                intent=intent,
                action=action,
                reply=reply,
                needs_human=needs_human
            )

        except Exception as e:

            # Safe fallback
            error = type(e).__name__

            intent = "OTHER"
            action = "ESCALATE"
            needs_human = True
           # print(f"TICKET===={ticket.ticket_id}====error : {error}")
            return TicketOut(
                request_id=request_id,
                intent=intent,
                action=action,
                reply=HOLDING_REPLY,
                needs_human=needs_human
            )

        finally:

            # Exactly ONE log line per request
            duration_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2
            )
           # print(f"TICKET===={ticket.ticket_id}")
            log_json(
                event="ticket_done",
                request_id=request_id,
                ticket_id=ticket.ticket_id,
                intent=intent,
                action=action,
                needs_human=needs_human,
                duration_ms=duration_ms,
                error=error
            )

    return app

app = make_app()




