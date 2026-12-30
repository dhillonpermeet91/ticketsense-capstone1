# ticketsense-capstone1
TicketSense is a small LLM-based service that sits in front of Kartly's order desk.

# TicketSense — Kartly Order-Desk

TicketSense is a customer-support ticket classification and order-resolution project for **Kartly**, an Indian online shop. It is designed to label incoming customer messages, resolve eligible routine order requests using Kartly's order tools, avoid sending unverified information, operate within Groq free-tier limits, and expose the workflow through an API.

## Project workflow

The notebook-exported Python source is organized into six parts:

1. **Setup** — installs/imports dependencies, configures the Groq client, model cache, usage tracking, request pacing, retry behavior, cost helpers, mock order backend, and dataset.
2. **Baseline and cost** — runs a zero-shot intent classifier against a small labelled sample and reports accuracy, token usage, and estimated cost.
3. **Dataset engineering** — maps the source dataset's intents into Kartly's supported scope and creates separate development, test, and few-shot example pools.
4. **Prompts and structured output** — defines and parses a Pydantic output contract, compares three prompt versions, evaluates them, and selects a winning prompt.
5. **Resolution agent** — implements a ReAct-style agent using order and policy tools, with a JSON protocol and bounded steps.
6. **Trust, scale, and API** — verifies agent replies before sending them, classifies batches asynchronously with retry and pacing controls, compares models on the held-out test set, and exposes a FastAPI service with tests.

## Dataset

The project loads the training split of:

`bitext/Bitext-customer-support-llm-chatbot-training-dataset`

The source describes the dataset as containing **26,872 rows**, with columns `flags`, `instruction`, `category`, `intent`, and `response`. The `instruction` field is treated as the customer's message.

Kartly's order desk handles these 12 intents:

| Category | Intents |
|---|---|
| ORDER | `cancel_order`, `change_order`, `place_order`, `track_order` |
| REFUND | `check_refund_policy`, `get_refund`, `track_refund` |
| SHIPPING | `change_shipping_address`, `set_up_shipping_address` |
| DELIVERY | `delivery_options`, `delivery_period` |
| CANCEL | `check_cancellation_fee` |

All other source intents are mapped to `OTHER`, representing the human-support queue.

The source builds:
- `SAMPLE`: 20 labelled tickets for the initial baseline (12 in-scope and 8 `OTHER`).
- `AGENT_SET`: 32 agent-evaluation tickets (8 each for `track_order`, `cancel_order`, `get_refund`, and `track_refund`).
- `RESERVED`: normalized message text from `SAMPLE` and `AGENT_SET`, excluded from later splits.
- `DEV`: 30 tickets for prompt development.
- `TEST`: 60 tickets for final evaluation.
- `POOL`: 30 tickets reserved as the source of few-shot examples.

The `DEV`, `TEST`, and `POOL` sets are intended to be disjoint. The notebook explicitly states that `TEST` should be used for final evaluation and not as a source of few-shot examples; few-shot examples should come from `POOL` only.

## Models and LLM configuration

The source uses Groq's OpenAI-compatible Chat Completions endpoint:

`https://api.groq.com/openai/v1`

Model identifiers configured in the source:

- `SMALL = "openai/gpt-oss-20b"`
- `LARGE = "openai/gpt-oss-120b"`

The shared model helpers use deterministic temperature settings and JSON mode by default. The source also includes:
- synchronous `llm()` and asynchronous `allm()` helpers;
- a disk-backed response cache;
- token and latency usage tracking;
- request/token pacing;
- retry handling for rate limits, timeouts, connection errors, and server errors;
- stand-in model functions for testing invalid model output and service failures.

The source's cache can be directed with `TS_CACHE_DIR`. In Colab, `SAVE_CACHE_TO_DRIVE` controls whether the cache is stored in Google Drive.

## Requirements

The source installs or imports these main packages:

- `openai`
- `datasets`
- `fastapi`
- `httpx`
- `pydantic`

It also uses Python standard-library modules including `asyncio`, `copy`, `hashlib`, `json`, `os`, `random`, `re`, `statistics`, `tempfile`, `time`, `uuid`, and `datetime`.

The source is written as a Google Colab notebook export and includes Colab-specific secret lookup and optional Google Drive cache mounting. It also includes a FastAPI `TestClient` for in-process API tests.

## Setup

### 1. Use a supported Python environment

Use a Python environment with the packages listed above. The source's Part 0.1 cell attempts to install missing packages automatically.

### 2. Configure the Groq API key

Set the `GROQ_API_KEY` environment variable before running the source outside Colab.

For Google Colab, the source also checks Colab Secrets for `GROQ_API_KEY` and can prompt for the key using `getpass` if needed. The key is not printed by the source.

Example for a local shell:

```bash
# Linux/macOS
export GROQ_API_KEY="your_groq_api_key"

# PowerShell
$env:GROQ_API_KEY="your_groq_api_key"
```

Do not commit the API key to source control.

### 3. Run the source

The file is an exported notebook-style script, not a small standalone command-line application. Run its cells/sections in order, starting with Part 0. The later parts depend on variables and helpers initialized earlier.

In Google Colab, the original notebook link recorded in the source is:

https://colab.research.google.com/drive/1boELZJPZjR-Y4CBt42zHxzRerXj-WyZh

## Main components

### Intent classification

- `LABELS` contains the 12 supported intents plus `OTHER`.
- `classify_v1()` is the initial zero-shot baseline.
- `TicketLabel` defines a Pydantic structured-output contract.
- `parse_label()` parses and validates model output.
- `PROMPTS`, `build_messages()`, and `classify()` support prompt-version comparisons.
- `score()` and `run_eval()` calculate evaluation results.

### Order-resolution tools and agent

The mock Kartly backend maintains an in-memory `DB` and provides order/policy operations. The agent tool set includes:

- `get_order`
- `track_shipment`
- `get_refund_status`
- `get_policy`
- `cancel_order`
- `handoff_to_human`

`run_agent()` executes the ReAct-style tool loop and returns an `AgentResult`. The source uses mock order records and policy rules for the assignment workflow.

### Verification and safe fallback

`verify()` checks agent results for problems, and `gate()` escalates results that fail verification. `guarded_agent()` combines the agent and verification flow. The intended safety behavior is to route uncertain or unsafe cases to a human rather than send an unverified answer.

### Batch classification

The async batch section provides `classify_one()` and `classify_batch()`. It is designed around:
- a timeout for each model call;
- retries for transient failures;
- exponential backoff with jitter;
- honoring the server's `retry-after` value for rate limits;
- concurrency control.

### FastAPI

The service is created by `make_app()` and defines:

- `GET /healthz` — health check returning `{"status": "ok"}`.
- `POST /tickets` — accepts a ticket ID and customer message and returns a request ID, intent, action, reply, and human-escalation flag.

The input model requires a non-empty message of at most 2,000 characters and forbids extra fields. The source includes a request-ID response header and tests for the health endpoint, invalid input, successful order tracking, invalid model output, and model/API failure.

## Running the tests

The source defines five API tests and runs them with the provided `run_tests()` helper:

- `test_healthz`
- `test_bad_input_422`
- `test_happy_path`
- `test_garbage_model_goes_to_human`
- `test_model_down_goes_to_human`

The happy-path test uses the real model helper and therefore requires a working Groq API key. The stand-in failure-path tests are designed not to make live model calls.

## Evaluation and outputs

The notebook records and compares:
- intent accuracy;
- invalid-output rate;
- per-label/per-category performance;
- token usage per ticket;
- median and p95 latency;
- estimated cost per 1,000 tickets;
- agent action accuracy;
- verification catches, unverified replies, and policy violations;
- API test results.

The source includes a final success-criteria summary that reports whether the target metrics and tests have been met. Model selection is performed in code using the evaluation reports; the source's example rule is to choose the least expensive model meeting the stated accuracy threshold, or otherwise the most accurate model.

## Important notes

- The project uses a **mock in-memory order database**. It is an assignment/demo backend, not a connection to a production order-management system.
- Keep `GROQ_API_KEY` secret and out of version control.
- Run sections in order because later sections rely on objects created earlier.
- Preserve the separation between `DEV`, `TEST`, and `POOL`; do not use `TEST` examples for few-shot prompting.
- The source includes Colab-specific behavior (Secrets and Drive mounting). Outside Colab, provide the API key through the environment and configure cache storage as needed.
- The notebook's stated objective is safe ticket handling; uncertain, invalid, or failed cases should be escalated to human support.

## Source

Primary source: `permeet_referencenotebookforticketsense.py`
