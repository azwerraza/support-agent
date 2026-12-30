"""Web app: customer chat at /, staff approvals at /staff."""
import os
import re
import secrets
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command
from pydantic import BaseModel, Field

from support.config import make_llm, make_storage
from support.graph import build_graph
from support.seed import CUSTOMERS

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="Customer Support Multi-Agent System")


@lru_cache(maxsize=1)
def services():
    store, saver = make_storage()
    return build_graph(make_llm(), store, saver), store


@app.exception_handler(Exception)
def on_error(request, exc):
    import logging
    logging.getLogger("support").error("request failed", exc_info=exc)
    return JSONResponse({"detail": f"Server error ({type(exc).__name__}). Check the server log."}, 500)


class ChatIn(BaseModel):
    customer_id: str
    thread_id: str = Field(pattern=r"^[A-Za-z0-9-]{8,64}$")
    message: str = Field(min_length=1, max_length=1000)


class DecisionIn(BaseModel):
    thread_id: str
    tool_call_id: str
    approved: bool
    note: str = Field(default="", max_length=300)


class OrderIn(BaseModel):
    customer_id: str
    item: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9 ,.()-]+$")
    amount: int = Field(ge=1, le=1_000_000)
    status: Literal["processing", "shipped", "delivered"]
    days_since_delivery: int = Field(default=0, ge=0, le=365)
    final_sale: bool = False


def config_for(thread_id):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}


def view(graph, thread_id, customer_id=None):
    state = graph.get_state(config_for(thread_id))
    values = state.values
    if customer_id and values and values["customer_id"] != customer_id:
        raise HTTPException(403, "This conversation belongs to another customer.")
    messages = [
        {"role": "user" if isinstance(m, HumanMessage) else "assistant", "text": str(m.text)}
        for m in values.get("messages", [])
        if isinstance(m, (HumanMessage, AIMessage)) and str(m.text).strip()
    ]
    return {"messages": messages, "agent": values.get("next_agent"), "order_id": values.get("order_id"),
            "approval_status": values.get("approval_status"),
            "pending": state.interrupts[0].value if state.interrupts else None}


def sync_pending(store, thread_id, result):
    if result["pending"]:
        store.set_pending(thread_id, result["pending"])
    else:
        store.clear_pending(thread_id)


@app.get("/")
def chat_page():
    return FileResponse(WEB / "index.html")


@app.get("/staff")
def staff_page():
    return FileResponse(WEB / "staff.html")


@app.get("/api/customers")
def customers():
    return CUSTOMERS


@app.get("/api/thread/{thread_id}")
def thread(thread_id: str, customer_id: str):
    if customer_id not in CUSTOMERS:
        raise HTTPException(400, "Unknown customer.")
    graph, store = services()
    with store.lock(thread_id):  # wait for a running approval, so the reply is not missed
        return view(graph, thread_id, customer_id)


@app.post("/api/chat")
def chat(body: ChatIn):
    if body.customer_id not in CUSTOMERS:
        raise HTTPException(400, "Unknown customer.")
    graph, store = services()
    with store.lock(body.thread_id):
        if view(graph, body.thread_id, body.customer_id)["pending"]:
            raise HTTPException(409, "Please wait: a request is awaiting staff approval.")
        try:
            graph.invoke({"messages": [HumanMessage(body.message)], "customer_id": body.customer_id},
                         config_for(body.thread_id))
        finally:  # keep the approval queue right even if the model fails part-way
            result = view(graph, body.thread_id)
            sync_pending(store, body.thread_id, result)
    return result


def require_staff(password):
    expected = os.getenv("STAFF_PASSWORD")
    if not expected:
        raise HTTPException(503, "STAFF_PASSWORD is not set on the server.")
    if not secrets.compare_digest((password or "").encode(), expected.encode()):
        raise HTTPException(401, "Wrong staff password.")


@app.get("/api/staff/pending")
def pending(x_staff_password: str = Header(default="")):
    require_staff(x_staff_password)
    _, store = services()
    return store.list_pending()


@app.post("/api/staff/orders")
def add_order(body: OrderIn, x_staff_password: str = Header(default="")):
    require_staff(x_staff_password)
    if body.customer_id not in CUSTOMERS:
        raise HTTPException(400, "Unknown customer.")
    _, store = services()
    delivered = None
    if body.status == "delivered":
        delivered = (date.today() - timedelta(days=body.days_since_delivery)).isoformat()
    order = body.model_dump(exclude={"days_since_delivery"})
    return {"order_id": store.add_order({**order, "delivered_on": delivered})}


@app.post("/api/staff/decision")
def decide(body: DecisionIn, x_staff_password: str = Header(default="")):
    require_staff(x_staff_password)
    graph, store = services()
    with store.lock(body.thread_id):
        current = view(graph, body.thread_id)["pending"]
        if not current or current["tool_call_id"] != body.tool_call_id:
            raise HTTPException(409, "This request is no longer pending.")
        try:
            graph.invoke(Command(resume={"approved": body.approved, "note": body.note}),
                         config_for(body.thread_id))
        finally:
            sync_pending(store, body.thread_id, view(graph, body.thread_id))
    return {"ok": True}