"""Order, refund and policy tools.

The customer ID comes from the graph state, never from the model, so an agent cannot
reach another customer's orders. Refunds and cancellations are only *requested* by the
model; they run after a human approves (see graph.py).
"""
import json
import re
from datetime import date
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
SENSITIVE = {"cancel_order", "process_refund"}
RETURN_WINDOW_DAYS = 30


def owned_order(store, order_id, customer_id):
    order = store.get_order(str(order_id).strip().lstrip("#"))
    return order if order and order["customer_id"] == customer_id else None


def cancel_problem(store, order):
    if order is None:
        return "No such order on your account."
    if order["status"] != "processing":
        return f"Order {order['order_id']} is {order['status']}; only processing orders can be cancelled."
    return None


def refund_problem(store, order):
    if order is None:
        return "No such order on your account."
    if store.get_refund(order["order_id"]):
        return "This order has already been refunded."
    if order["final_sale"]:
        return "Final sale items are not refundable."
    if order["status"] == "cancelled":
        return None
    if order["status"] != "delivered":
        return f"Order is {order['status']}; only delivered or cancelled orders can be refunded."
    age = (date.today() - date.fromisoformat(order["delivered_on"])).days
    if age > RETURN_WINDOW_DAYS:
        return f"Delivered {age} days ago, outside the {RETURN_WINDOW_DAYS}-day window."
    return None


def build_tools(store):
    Customer = Annotated[str, InjectedState("customer_id")]

    @tool
    def list_my_orders(customer_id: Customer) -> str:
        """List all orders of the current customer."""
        return json.dumps(store.list_orders(customer_id))

    @tool
    def check_order_status(order_id: str, customer_id: Customer) -> str:
        """Get the status and details of one order."""
        order = owned_order(store, order_id, customer_id)
        return json.dumps(order) if order else "No such order on your account."

    @tool
    def check_refund_eligibility(order_id: str, customer_id: Customer) -> str:
        """Check whether an order can be refunded."""
        order = owned_order(store, order_id, customer_id)
        problem = refund_problem(store, order)
        return f"Not eligible: {problem}" if problem else f"Eligible: refund of Rs. {order['amount']}."

    @tool
    def cancel_order(order_id: str) -> str:
        """Request cancellation of an order. A staff member must approve it."""
        raise RuntimeError("runs only through the approval step")

    @tool
    def process_refund(order_id: str, reason: str) -> str:
        """Request a refund for an order. A staff member must approve it."""
        raise RuntimeError("runs only through the approval step")

    @tool
    def search_policies(query: str) -> str:
        """Search the returns, refunds, cancellation and shipping policies."""
        words = set(re.findall(r"[a-z]{3,}", query.lower()))
        docs = [p.read_text(encoding="utf-8") for p in sorted(POLICY_DIR.glob("*.md"))]
        docs.sort(key=lambda d: -sum(d.lower().count(w.rstrip("s")) for w in words))
        return "\n\n".join(docs[:2])

    return {
        "order_agent": [list_my_orders, check_order_status, cancel_order],
        "refund_agent": [list_my_orders, check_refund_eligibility, process_refund],
        "policy_agent": [search_policies],
    }
