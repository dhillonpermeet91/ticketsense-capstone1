"""TicketSense: Kartly LLM order-support service.

Run: export GROQ_API_KEY=... && uvicorn main:app --reload
"""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from copy import deepcopy
from datetime import date
from typing import Literal, Optional

from fastapi import FastAPI, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from fastapi.responses import FileResponse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SMALL = "openai/gpt-oss-20b"
LARGE = "openai/gpt-oss-120b"
MODEL = os.getenv("TICKETSENSE_MODEL", SMALL)
TODAY = date.today().isoformat()

LABELS = ["cancel_order", "change_order", "place_order", "track_order",
          "check_refund_policy", "get_refund", "track_refund",
          "change_shipping_address", "set_up_shipping_address",
          "delivery_options", "delivery_period", "check_cancellation_fee", "OTHER"]
AGENT_INTENTS = {"track_order", "cancel_order", "get_refund", "track_refund"}
ACTIONS = {"SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"}
HOLDING_REPLY = "Thanks for writing to Kartly. A colleague is looking at your request and will reply within 24 hours."
ASK_ID_REPLY = "Thanks for writing to Kartly. Please reply with your order id (it starts with KRT-) so we can help."

POLICY = {
    "cancel": "Orders that are placed or packed can be cancelled free of charge. Shipped or delivered orders cannot be cancelled; offer a return instead.",
    "return": "Items can be returned within 7 days of delivery.",
    "refund": "A refund can be started for a delivered order within 7 days of delivery if the order amount is Rs 5000 or less and no refund exists yet. Anything else needs a human.",
    "cancelled_refund": "Cancelled orders are refunded automatically to the original payment method in 5-7 days.",
    "delivery": "Standard delivery takes 3-6 days after the order is placed.",
}

# Replace this in-memory sample store with your production order database.
ORDERS: dict[str, dict] = {}
DB = ORDERS

def register_order(order_id: str, order: dict) -> None:
    """Add/update an order in the in-memory demo store."""
    DB[order_id] = deepcopy(order)

def days_since(iso_date: str) -> int:
    return (date.fromisoformat(TODAY) - date.fromisoformat(iso_date)).days

def refund_allowed(order: dict) -> bool:
    return (order.get("status") == "delivered" and order.get("refund") is None
            and order.get("amount_inr", 10**12) <= 5000
            and order.get("delivery_date") is not None
            and days_since(order["delivery_date"]) <= 7)

# One LLM gateway; temperature=0 and JSON mode keep outputs predictable.
_client = None
def get_client():
    global _client
    if _client is None:
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY environment variable is required")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Install dependencies with: pip install openai fastapi uvicorn pydantic") from exc
        _client = OpenAI(base_url=GROQ_BASE_URL, api_key=key, max_retries=2, timeout=30)
    return _client

def llm(messages: list[dict], model: str = MODEL, max_tokens: int = 800) -> dict:
    response = get_client().chat.completions.create(
        model=model, messages=messages, temperature=0, max_tokens=max_tokens,
        response_format={"type": "json_object"},
        extra_body={"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {},
    )
    usage = response.usage
    return {"content": response.choices[0].message.content or "",
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0}

LABEL_GUIDE = """- cancel_order: cancel an existing order.
- change_order: modify an existing order.
- place_order: create a new order.
- track_order: check order status, location, or arrival.
- check_refund_policy: ask about refund rules or eligibility.
- get_refund: request or initiate a refund.
- track_refund: check refund status.
- change_shipping_address: change an existing order's address.
- set_up_shipping_address: save a new address.
- delivery_options: ask about delivery methods.
- delivery_period: ask about delivery timeframes.
- check_cancellation_fee: ask about cancellation charges.
- OTHER: anything outside these categories."""
CLASSIFIER_PROMPT = f"""Role: You are TicketSense, Kartly's customer-support intent classifier.
Content: Select exactly one intent from this list. Do not infer facts or guess.
{LABEL_GUIDE}
Use low confidence when uncertain.
Output: Return JSON only: {{\"intent\": \"label\", \"confidence\": \"high|low\", \"summary\": \"at most 15 words\"}}."""

class TicketLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    intent: Literal["cancel_order", "change_order", "place_order", "track_order",
                    "check_refund_policy", "get_refund", "track_refund",
                    "change_shipping_address", "set_up_shipping_address",
                    "delivery_options", "delivery_period", "check_cancellation_fee", "OTHER"]
    confidence: Literal["high", "low"]
    summary: str = Field(max_length=120)

def parse_label(raw: str) -> TicketLabel | None:
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            value.pop("reasoning", None)
        return TicketLabel.model_validate(value)
    except (json.JSONDecodeError, ValidationError, TypeError):
        return None

def classify(text: str, call=llm, model: str = MODEL) -> dict:
    started = time.perf_counter()
    fallback = {"intent": "OTHER", "confidence": "low", "summary": "",
                "valid": False, "needs_human": True, "decided_by": "fallback: invalid AI answer",
                "prompt_tokens": 0, "completion_tokens": 0}
    try:
        result = call([{"role": "system", "content": CLASSIFIER_PROMPT},
                       {"role": "user", "content": text}], model)
        label = parse_label(result.get("content", ""))
        if label is None:
            return fallback | {"latency_ms": round((time.perf_counter()-started)*1000, 1)}
        return {"intent": label.intent, "confidence": label.confidence, "summary": label.summary,
                "valid": True, "needs_human": label.intent == "OTHER" or label.confidence == "low",
                "decided_by": "ai", "prompt_tokens": result.get("prompt_tokens", 0),
                "completion_tokens": result.get("completion_tokens", 0),
                "latency_ms": round((time.perf_counter()-started)*1000, 1)}
    except Exception as exc:
        return fallback | {"decided_by": f"fallback: {type(exc).__name__}",
                           "latency_ms": round((time.perf_counter()-started)*1000, 1)}

# Deterministic tools. The LLM chooses a command; Python executes it.
def get_order(order_id: str) -> dict:
    order = DB.get(order_id)
    if order is None:
        return {"error": "order not found"}
    out = deepcopy(order)
    out.update(order_id=order_id,
               days_since_delivery=days_since(order["delivery_date"]) if order.get("delivery_date") else None)
    return out

def track_shipment(order_id: str) -> dict:
    order = DB.get(order_id)
    if not order:
        return {"error": "order not found"}
    return {"order_id": order_id, **{k: order.get(k) for k in
            ("status", "courier", "tracking_id", "ship_date", "eta", "delivery_date")}}

def get_refund_status(order_id: str) -> dict:
    if order_id not in DB:
        return {"error": "order not found"}
    return {"order_id": order_id, "refund": deepcopy(DB[order_id].get("refund"))}

def get_policy(topic: str) -> dict:
    return {"topic": topic, "policy": POLICY[topic]} if topic in POLICY else {"error": "unknown policy topic"}

def cancel_order(order_id: str) -> dict:
    order = DB.get(order_id)
    if not order:
        return {"ok": False, "error": "order not found"}
    if order.get("status") not in {"placed", "packed"}:
        return {"ok": False, "error": f"cannot cancel an order that is {order.get('status')}"}
    order["status"] = "cancelled"
    order["refund"] = {"status": "processing", "amount_inr": order["amount_inr"], "initiated_on": TODAY}
    return {"ok": True, "order_id": order_id, "status": "cancelled", "refund_amount_inr": order["amount_inr"]}

def handoff_to_human(reason: str) -> dict:
    return {"ok": True, "queue": "human", "reason": reason}

TOOLS = {"get_order": get_order, "track_shipment": track_shipment,
         "get_refund_status": get_refund_status, "get_policy": get_policy,
         "cancel_order": cancel_order, "handoff_to_human": handoff_to_human}

AGENT_RULES = f"""Role: You are Kartly's order-support resolution assistant. Current date: {TODAY}.
Tools are commands the application executes: get_order(order_id), track_shipment(order_id),
get_refund_status(order_id), get_policy(topic), cancel_order(order_id), handoff_to_human(reason).
Policy: placed/packed orders may be cancelled; shipped or recently delivered orders get a return offer.
Refunds can start only for delivered orders within 7 days, amount <= Rs 5000, and no existing refund.
Existing refunds and tracking requests use SHARE_STATUS. Unknown/missing order id uses ASK_ORDER_ID.
Other refund cases go to ESCALATE. Final actions: {sorted(ACTIONS)}.
Reply briefly and politely. Use only order ids, amounts, dates and tracking ids in tool observations.
Return either {{\"thought\":\"...\",\"action\":\"tool_name\",\"arguments\":{{...}}}} or
{{\"final\":{{\"action\":\"ACTION\",\"reply\":\"...\"}}}}. JSON only."""
FIRST_STEP = "Write the next step as one JSON object. If an order id is present, first call get_order."
NEXT_STEP = "Return one JSON object: a tool command or a final answer wrapped in final."

class AgentResult(BaseModel):
    action: Literal["SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND", "ESCALATE", "ASK_ORDER_ID"]
    reply: str
    steps: list[dict] = Field(default_factory=list)
    observations: list[dict] = Field(default_factory=list)
    needs_human: bool = False
    decided_by: str = "ai"

def run_agent(ticket_text: str, model: str = LARGE, max_steps: int = 6, call=llm) -> AgentResult:
    messages = [{"role": "system", "content": AGENT_RULES},
                {"role": "user", "content": f"Customer ticket:\n{ticket_text}\n\n{FIRST_STEP}"}]
    steps, observations = [], []
    order_match = re.search(r"KRT-\d{6}", ticket_text)
    for _ in range(max_steps):
        try:
            answer = call(messages, model, max_tokens=1000)
            raw = answer.get("content", "")
            data = json.loads(raw)
            messages.append({"role": "assistant", "content": raw})
        except Exception as exc:
            return AgentResult(action="ESCALATE", reply=HOLDING_REPLY, steps=steps,
                               observations=observations, needs_human=True,
                               decided_by=f"fallback: {type(exc).__name__}")
        final = data.get("final", data if "action" in data and "arguments" not in data else None)
        if final is not None:
            if not isinstance(final, dict) or final.get("action") not in ACTIONS:
                observation = {"error": "final.action must be one of the allowed actions"}
            elif order_match and not any(s["action"] == "get_order" for s in steps) and final["action"] != "ESCALATE":
                observation = {"error": "You must call get_order before giving a final answer."}
            else:
                action = final["action"]
                return AgentResult(action=action, reply=ASK_ID_REPLY if action == "ASK_ORDER_ID" else str(final.get("reply", HOLDING_REPLY)),
                                   steps=steps, observations=observations, needs_human=action == "ESCALATE")
        else:
            name, args = data.get("action"), data.get("arguments", {})
            if not isinstance(name, str) or name not in TOOLS:
                observation = {"error": f"unknown tool {name!r}"}
            elif not isinstance(args, dict):
                observation = {"error": "bad arguments: arguments must be an object"}
            else:
                try:
                    observation = TOOLS[name](**args)
                    steps.append({"action": name, "arguments": args, "observation": observation})
                except (TypeError, ValueError) as exc:
                    observation = {"error": f"bad arguments: {exc}"}
        observations.append(observation)
        messages.append({"role": "user", "content": "Observation: " + json.dumps(observation) + "\n\n" + NEXT_STEP})
    return AgentResult(action="ESCALATE", reply=HOLDING_REPLY, steps=steps,
                       observations=observations, needs_human=True, decided_by="fallback: step limit")

AMOUNT_RE = r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)"
def verify(result: AgentResult, intent: str | None = None) -> list[str]:
    seen = json.dumps(result.observations, ensure_ascii=False)
    problems = []
    for oid in re.findall(r"KRT-\d{6}", result.reply):
        if oid not in seen: problems.append(f"unobserved order id {oid}")
    allowed_amounts = {x.replace(",", "") for x in re.findall(r'"(?:amount_inr|refund_amount_inr)":\s*(\d+)', seen)}
    allowed_amounts |= {x.replace(",", "") for x in re.findall(AMOUNT_RE, seen)}
    for amount in re.findall(AMOUNT_RE, result.reply):
        if amount.replace(",", "") not in allowed_amounts: problems.append(f"unobserved amount {amount}")
    for value in re.findall(r"\d{4}-\d{2}-\d{2}|TRK\d{9}", result.reply):
        if value not in seen: problems.append(f"unobserved fact {value}")
    if re.search(r"\[[^\]]+\]|\{[^}]+\}", result.reply): problems.append("reply contains placeholder")
    successful_cancel = any(s["action"] == "cancel_order" and s["observation"].get("ok") is True for s in result.steps)
    if any(s["action"] == "cancel_order" and s["observation"].get("ok") is True for s in result.steps) and result.action != "CANCEL_ORDER":
        problems.append("successful cancellation must be reported as CANCEL_ORDER")
    if result.action == "CANCEL_ORDER" and (not successful_cancel or (intent and intent != "cancel_order")):
        problems.append("CANCEL_ORDER not authorized")
    if result.action == "START_REFUND":
        eligible = any(s.get("action") == "get_order" and (o := s.get("observation", {})).get("status") == "delivered"
                       and o.get("refund") is None and o.get("amount_inr", 10**9) <= 5000
                       and o.get("days_since_delivery", 999) <= 7 for s in result.steps)
        if not eligible or (intent and intent != "get_refund"): problems.append("START_REFUND not authorized")
    if result.action in {"SHARE_STATUS", "CANCEL_ORDER", "OFFER_RETURN", "START_REFUND"} and not any(s["action"] == "get_order" and "error" not in s["observation"] for s in result.steps):
        problems.append("final action requires successful get_order")
    return problems

def guarded_agent(ticket_text: str, model: str = LARGE, intent: str | None = None, call=llm) -> AgentResult:
    result = run_agent(ticket_text, model=model, call=call)
    problems = verify(result, intent)
    if problems:
        return result.model_copy(update={"action": "ESCALATE", "reply": HOLDING_REPLY,
            "needs_human": True, "decided_by": f"fallback: verify failed: {problems[0]}"})
    return result

class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str
    text: str = Field(min_length=1, max_length=2000)

class TicketOut(BaseModel):
    request_id: str
    intent: str
    action: str
    reply: str
    needs_human: bool

def make_app(call=llm) -> FastAPI:
    app = FastAPI(title="Kartly TicketSense API", version="1.0.0")

    @app.get("/")
    def home():
        return FileResponse(BASE_DIR / "index.html")
              
    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.exception_handler(RequestValidationError)
    async def rejected(request: Request, err: RequestValidationError):
        request_id = str(uuid.uuid4())
        return JSONResponse(status_code=422, headers={"X-Request-ID": request_id},
            content={"request_id": request_id, "detail": jsonable_encoder(err.errors())})

    @app.post("/tickets", response_model=TicketOut)
    def process_ticket(ticket: TicketIn, response: Response):
        request_id = str(uuid.uuid4())
        response.headers["X-Request-ID"] = request_id
        started = time.perf_counter()
        intent, action, reply, needs_human, error = "OTHER", "ESCALATE", HOLDING_REPLY, True, None
        try:
            pred = classify(ticket.text, call=call, model=MODEL)
            intent, needs_human = pred["intent"], pred["needs_human"]
            if intent in AGENT_INTENTS and not needs_human:
                result = guarded_agent(ticket.text, model=LARGE, intent=intent, call=call)
                action, reply, needs_human = result.action, result.reply, result.needs_human
            return TicketOut(request_id=request_id, intent=intent, action=action,
                             reply=reply, needs_human=needs_human)
        except Exception as exc:
            error = type(exc).__name__
            return TicketOut(request_id=request_id, intent="OTHER", action="ESCALATE",
                             reply=HOLDING_REPLY, needs_human=True)
        finally:
            print(json.dumps({"event": "ticket_done", "request_id": request_id,
                "ticket_id": ticket.ticket_id, "intent": intent, "action": action,
                "needs_human": needs_human, "duration_ms": round((time.perf_counter()-started)*1000, 2),
                "error": error}))
    return app

app = make_app()
