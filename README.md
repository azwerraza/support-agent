# Customer Support Multi-Agent System with Human-in-the-Loop

A LangGraph supervisor routes each customer message to an Order, Refund or Policy agent.
Refunds and cancellations pause the graph until a staff member approves or rejects them.
All customers and orders are synthetic.

## How it works

```mermaid
flowchart LR
  U[Customer message] --> S[Supervisor]
  S --> O[Order Agent]
  S --> R[Refund Agent]
  S --> P[Policy Agent]
  O & R -->|refund or cancel| V[prepare: check the rules]
  V -->|valid| A[approval: interrupt]
  V -->|invalid| B[back to the agent]
  A -->|staff approves or rejects| C[app writes the outcome]
```

Each agent also has safe tools (status, eligibility, policy search) that run without approval.

| Requirement | Where |
|---|---|
| Supervisor and agents | `support/graph.py` |
| Custom state schema | `SupportState` in `support/graph.py` |
| Approval interrupt and resume | `approval()` in `support/graph.py`, `/api/staff/decision` in `app.py` |
| SQLite / Redis checkpointing | `support/config.py` |
| Tools and business rules | `support/tools.py` |

**Routing:** clear "cancel" and "refund" requests are routed by rule, and a bare order number
stays with the task that asked for it. Other messages are classified by the LLM.

**After a decision:** the app writes the outcome message itself, so it never depends on the model.

**Staff page:** besides approvals, staff can add a new sample order to try the flow with.

Safety: the customer ID comes from the graph state, not the model, so agents only see that
customer's orders. The rules are checked before asking staff and again after approval.

## Run on Windows (VS Code terminal)

Needs Python 3.12 or newer.

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt -c constraints.txt
copy .env.example .env
```

Open `.env`, add an API key (`GROQ_API_KEY` by default) and set `STAFF_PASSWORD`. Then:

```
.venv\Scripts\python -m uvicorn app:app --reload
```

- Customer chat: http://127.0.0.1:8000
- Staff approvals: http://127.0.0.1:8000/staff

To use another model provider, set `LLM_PROVIDER` to `gemini` (with `GEMINI_API_KEY`) or
`openai` (with `OPENAI_API_KEY` and `LLM_MODEL`).

## Tracing (optional)

To see each step in LangSmith, add these to `.env`:

```
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-key
LANGSMITH_PROJECT=customer-support
```

## Tests

```
.venv\Scripts\python -m pytest
```

The tests use a scripted stand-in for the LLM and SQLite files, so they need no key. They cover
routing, approval, rejection, resume after restart, invalid requests and the web API.
They do not cover a real LLM or a Redis checkpointer.

## Demo script

| Customer | Type | What happens |
|---|---|---|
| Ayesha (C001) | Where is order 1001? | Order Agent answers |
| Ayesha | How long does shipping take? | Policy Agent answers |
| Ayesha | Cancel order 1001 | Pauses. Restart the server, then approve on `/staff` |
| Ayesha | Refund order 1002, the shoes are faulty | Pauses. Reject with a note |
| Ayesha | Refund order 1003 | Refused: outside 30 days |
| Staff | Add a "processing" order for Ayesha, then cancel it in chat | New orders need approval too |
| Ayesha | Where is order 2002? | Refused: another customer's order |

To reset local data, stop the server and delete the `.sqlite` files in `data/`.

## Deploy to Vercel

1. Create a free database at Redis Cloud (https://redis.io/try-free/). Choose Redis version 8 or
   newer, because the checkpointer needs its JSON and search features.
2. Copy the public endpoint and password into a URL: `redis://default:PASSWORD@HOST:PORT`
3. Push this folder to GitHub, then import the repository in Vercel.
4. In the Vercel project's environment variables add `REDIS_URL`, `LLM_PROVIDER`,
   your API key and `STAFF_PASSWORD`. Redeploy.
5. Run the demo script on the live site, including an approval.

To test Redis before deploying, put the same `REDIS_URL` in your local `.env`.

## Limits of this demo

- Customer "login" is a dropdown. A real system needs authentication, because anyone using the
  site can pick any sample customer.
- Policy search is simple keyword matching over four short documents.
- Refunds are recorded only; no payment is made.
## Project Status

Initial version completed and tested successfully.
