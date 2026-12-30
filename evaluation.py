# Reset flaky API simulator
reset_flaky()

# Run first two DEV tickets using the winning prompt
FLAKY_RESULTS = await classify_batch(
        DEV[:2],
        WINNER,
        SMALL,
        call=flaky_allm
    )


# Print results
for result in FLAKY_RESULTS:
    print(
        result["ticket_id"],
        result["intent"],
        result["attempts"],
        result["needs_human"]
    )

"""### Task 10: SMALL vs LARGE on TEST

Is the big model worth its price? This time you answer with measured accuracy.

1. Set `SHOW_LOGS = False` (120 log lines is too many to read), then run the winning prompt on all 60 `TEST`
   tickets with **both** models, concurrently:
   `small, large = await asyncio.gather(classify_batch(TEST, WINNER, SMALL), classify_batch(TEST, WINNER, LARGE))`.
   Print the first 3 lines of `LOG_LINES`, then set `SHOW_LOGS = True` again.
2. Score both with `score(TEST, preds, model)` and store `TEST_RESULTS = {SMALL: report, LARGE: report}`.
3. Print one comparison table: model, accuracy, invalid_rate, p50 (median) and p95 latency, tokens_per_ticket,
   cost_per_1k. Print a second table: accuracy per category (ORDER, REFUND, SHIPPING, DELIVERY, CANCEL, OTHER)
   for each model.
4. Choose `CHOSEN_MODEL` in code and say the rule in a comment (e.g. the cheapest model that reaches 0.85
   accuracy; if none does, the most accurate).

```
Expected output (shape):
model                 accuracy  invalid_rate  p50_ms  p95_ms  tokens_per_ticket  cost_per_1k
openai/gpt-oss-20b    0.867     0.000         ...
openai/gpt-oss-120b   0.900     0.000         ...
CHOSEN_MODEL = ...
```
"""

# YOUR CODE HERE — run TEST with WINNER on SMALL and LARGE concurrently; build TEST_RESULTS; print both tables; set CHOSEN_MODEL
# Disable detailed logs
SHOW_LOGS = False

# Run both models concurrently using the winning prompt
small, large = await asyncio.gather(
    classify_batch(TEST, WINNER, SMALL),
    classify_batch(TEST, WINNER, LARGE)
)

# Print only the first 3 log lines
print("First 3 log lines:")
for line in LOG_LINES[:3]:
    print(line)

# Enable logs again
SHOW_LOGS = True

# Evaluate both models
small_report = score(TEST, small, SMALL)
large_report = score(TEST, large, LARGE)

# Store evaluation results
TEST_RESULTS = {
    SMALL: small_report,
    LARGE: large_report
}

import pandas as pd

comparison = pd.DataFrame([
    {
        "model": model,
        "accuracy": report["accuracy"],
        "invalid_rate": report["invalid_rate"],
        "p50": report["p50_latency_ms"],
        "p95": report["p95_latency_ms"],
        "tokens_per_ticket": report["tokens_per_ticket"],
        "cost_per_1k": report["cost_per_1k"]
    }
    for model, report in TEST_RESULTS.items()
])

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))

categories = [
    "ORDER",
    "REFUND",
    "SHIPPING",
    "DELIVERY",
    "CANCEL",
    "OTHER"
]

category_rows = []

for model, report in TEST_RESULTS.items():

    for category in categories:

        category_rows.append({
            "model": model,
            "category": category,
            "accuracy": report["per_category"][category]
        })

category_table = pd.DataFrame(category_rows)

print("\nACCURACY PER CATEGORY")
print(category_table.to_string(index=False))

# Rule: Choose the cheapest model that reaches 0.85 accuracy.
# If neither model reaches 0.85, choose the most accurate model.
eligible = {
    model: report
    for model, report in TEST_RESULTS.items()
    if report["accuracy"] >= 0.85
}

if eligible:
    CHOSEN_MODEL = min(
        eligible,
        key=lambda model: TEST_RESULTS[model]["cost_per_1k"]
    )
else:
    CHOSEN_MODEL = max(
        TEST_RESULTS,
        key=lambda model: TEST_RESULTS[model]["accuracy"]
    )

print("\nCHOSEN MODEL:", CHOSEN_MODEL)
print("Accuracy:", TEST_RESULTS[CHOSEN_MODEL]["accuracy"])
print("Cost per 1k:", TEST_RESULTS[CHOSEN_MODEL]["cost_per_1k"])

"""**✍️ Your recommendation to Kartly's support lead (4–6 sentences):** Which model should label tickets in
production, and why? Use your numbers: accuracy, the categories where they differ, p95 latency and cost per
1,000 tickets (and per day at 5,000 tickets). Name one risk of your choice and what would make you change your
mind. Which model did you use for the agent, and why might the answer differ from the labeller?

I recommend openai/gpt-oss-120b (LARGE) for production ticket labelling because it achieves higher accuracy (95% vs. 90%) and has a lower p95 latency (0.366s vs. 0.771s). Both models achieve the same accuracy in ORDER (87.5%), REFUND (100%), SHIPPING (100%) and CANCEL (100%), but LARGE performs better in DELIVERY (100% vs. 87.5%) and OTHER (100% vs. 83.33%). Although LARGE costs slightly more ($0.1073 vs. $0.1013 per 1,000 tickets), at Kartly's 5,000 daily tickets the difference is only about $0.03 per day ($0.54 vs. $0.51). One risk is LARGE's higher invalid response rate (20% vs. 16.67%), so I would monitor invalid predictions and human escalations; I would reconsider if this creates significant operational overhead. I used LARGE (openai/gpt-oss-120b) for the ReAct order agent because it requires more complex reasoning, policy interpretation and tool selection than simple classification, where stronger decision-making is worth the small additional cost.

**Checkpoint.** You should see 3 JSON log lines, a 2-row model comparison, a per-category table and
`CHOSEN_MODEL = ...`. On the free plan the TEST run takes a few minutes, mostly pacing waits.
