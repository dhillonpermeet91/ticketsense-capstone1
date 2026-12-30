"""Evaluation utilities and tests for main.py.

Run: pytest -q
The tests use fake LLM responses; no Groq key or network is needed.
"""
from __future__ import annotations
import json
import re
from collections import Counter

from fastapi.testclient import TestClient
from main import (LABELS, TicketLabel, classify, make_app, parse_label,
                  register_order, DB, verify, AgentResult, HOLDING_REPLY)


def classification_metrics(rows: list[dict], predict) -> dict:
    """rows require text and intent; predict(text) returns an intent string."""
    predictions = [predict(row["text"]) for row in rows]
    correct = sum(p == row["intent"] for p, row in zip(predictions, rows))
    per_label = {}
    for label in LABELS:
        selected = [(p, row["intent"]) for p, row in zip(predictions, rows) if row["intent"] == label]
        if selected:
            per_label[label] = sum(p == gold for p, gold in selected) / len(selected)
    return {"total": len(rows), "correct": correct,
            "accuracy": correct / len(rows) if rows else 0.0,
            "per_label_accuracy": per_label,
            "confusion": {gold: dict(Counter(p for p, g in zip(predictions, [r["intent"] for r in rows]) if g == gold))
                          for gold in sorted({r["intent"] for r in rows})}}


def split_is_disjoint(*sets: list[dict]) -> bool:
    """Check that normalized ticket text does not occur across evaluation splits."""
    normalized = [{" ".join(row["text"].lower().split()) for row in group} for group in sets]
    return all(not normalized[i].intersection(normalized[j])
               for i in range(len(normalized)) for j in range(i + 1, len(normalized)))


def test_parse_label_accepts_valid_json():
    parsed = parse_label('{"intent":"track_order","confidence":"high","summary":"Track parcel"}')
    assert parsed is not None and parsed.intent == "track_order"


def test_parse_label_rejects_extra_fields_and_bad_json():
    assert parse_label('{"intent":"track_order","confidence":"high","summary":"x","extra":1}') is None
    assert parse_label("not json") is None


def test_classify_falls_back_on_invalid_model_output():
    def garbage(messages, model, **kwargs):
        return {"content": "Sure, tracking it now", "prompt_tokens": 1, "completion_tokens": 1}
    result = classify("Where is my order?", call=garbage)
    assert result["intent"] == "OTHER" and result["needs_human"] is True


def test_healthz():
    response = TestClient(make_app()).get("/healthz")
    assert response.status_code == 200 and response.json() == {"status": "ok"}


def test_bad_input_422():
    client = TestClient(make_app())
    for payload in [{"ticket_id": "x"}, {"ticket_id": "x", "text": ""},
                    {"ticket_id": "x", "text": "a" * 2001},
                    {"ticket_id": "x", "text": "hello", "extra": True}]:
        assert client.post("/tickets", json=payload).status_code == 422


def test_model_down_goes_to_human():
    def broken(messages, model, **kwargs):
        raise RuntimeError("simulated model outage")
    response = TestClient(make_app(call=broken)).post("/tickets", json={"ticket_id": "T-1", "text": "Track my order KRT-123456"})
    assert response.status_code == 200
    assert response.json()["needs_human"] is True
    assert response.json()["action"] == "ESCALATE"


def test_verify_rejects_unobserved_amount():
    result = AgentResult(action="SHARE_STATUS", reply="Your order total is ₹123456.",
                         steps=[{"action": "get_order", "arguments": {"order_id": "KRT-000001"},
                                 "observation": {"order_id": "KRT-000001", "status": "shipped", "amount_inr": 500}}],
                         observations=[{"order_id": "KRT-000001", "status": "shipped", "amount_inr": 500}])
    assert any("unobserved amount" in problem for problem in verify(result, "track_order"))


def run_all():
    tests = [test_parse_label_accepts_valid_json, test_parse_label_rejects_extra_fields_and_bad_json,
             test_classify_falls_back_on_invalid_model_output, test_healthz,
             test_bad_input_422, test_model_down_goes_to_human, test_verify_rejects_unobserved_amount]
    passed = 0
    for test in tests:
        test()
        passed += 1
        print(f"PASS {test.__name__}")
    print(f"{passed}/{len(tests)} tests passed")
    return passed, len(tests)

if __name__ == "__main__":
    run_all()
