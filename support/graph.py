"""Supervisor-based multi-agent graph with human approval.

supervisor -> order_agent | refund_agent | policy_agent
agent -> tools -> agent                      (safe tools)
agent -> prepare -> approval -> end          (refunds and cancellations)
"""
import re
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from .tools import SENSITIVE, build_tools, cancel_problem, owned_order, refund_problem

AGENTS = ("order_agent", "refund_agent", "policy_agent")
# A clear request ("cancel my order", "I want a refund") is routed by rule, not by the model.
ACTION = re.compile(r"\s*(please\s+|pls\s+|(can|could) you\s+|i\s*(want|need|would like)\s*(to\s+|a\s+)?)*"
                    r"(cancel|refund)\b", re.IGNORECASE)


def requested_agent(text):
    match = ACTION.match(text)
    if not match or "polic" in text.lower():
        return None
    return "order_agent" if match.group(match.lastindex).lower() == "cancel" else "refund_agent"


# A bare order number or yes/no answers the last question, so it stays with the same task.
FOLLOW_UP = re.compile(r"\W*((order\s*(id)?\W*)?\d{3,8}|yes|no|ok|okay|haan|han|nahi)\W*", re.IGNORECASE)


class SupportState(MessagesState):
    """Custom state schema (MessagesState already provides `messages`)."""
    customer_id: str
    order_id: Optional[str]
    next_agent: Optional[str]
    pending_action: Optional[dict]
    approval_status: Optional[str]  # None | pending | approved | rejected


SUPERVISOR_PROMPT = """You are the supervisor of a customer support team. Pick the agent for the
customer's latest message, using the conversation for context.
order_agent: order status, listing orders, cancelling an order.
refund_agent: refund eligibility or requesting a refund for the customer's own order.
policy_agent: general questions about returns, refunds, cancellations or shipping, and anything else.
Reply with the agent name only."""

COMMON = """ Only state facts returned by your tools. Never claim an action happened unless a
tool result says so. If you need an order ID and do not have it, ask or list the orders. Call at
most one tool at a time. Be brief and polite, in plain text. Amounts are in Pakistani rupees."""

PROMPTS = {
    "order_agent": "You are the Order Agent. You check orders and request cancellations. Do not handle "
                   "refunds; ask the customer to send the word refund with the order number." + COMMON,
    "refund_agent": "You are the Refund Agent. Check eligibility before requesting a refund." + COMMON,
    "policy_agent": "You are the Policy Agent. Search the policies and answer only from them." + COMMON,
}


def build_graph(llm, store, checkpointer):
    tools = build_tools(store)

    def supervisor(state):
        said = [str(m.text) for m in state["messages"] if isinstance(m, HumanMessage)]
        latest, agent = said[-1], None
        if FOLLOW_UP.fullmatch(latest):
            previous = state.get("next_agent")
            agent = next(filter(None, map(requested_agent, reversed(said[:-1]))), None)
            if agent is None and previous in ("order_agent", "refund_agent"):
                agent = previous
        if agent is None:
            # Send the chat as one block of text, so the model classifies it instead of replying to it.
            chat = "\n".join(f"{'Customer' if isinstance(m, HumanMessage) else 'Support'}: {m.text}"
                             for m in state["messages"][-8:]
                             if isinstance(m, (HumanMessage, AIMessage)) and str(m.text).strip())
            reply = llm.invoke([SystemMessage(SUPERVISOR_PROMPT), HumanMessage(chat)])
            found = re.search("|".join(AGENTS), str(reply.text).lower())
            agent = requested_agent(latest) or (found.group(0) if found else "policy_agent")
            # The Order Agent cannot refund, so never leave a refund request with it.
            if agent == "order_agent" and "refund" in latest.lower() and "cancel" not in latest.lower():
                agent = "refund_agent"
        return {"next_agent": agent, "pending_action": None, "approval_status": None}

    def make_agent(name):
        model = llm.bind_tools(tools[name])

        def agent(state):
            reply = model.invoke([SystemMessage(PROMPTS[name]), *state["messages"]])
            update = {"messages": [reply]}
            for call in reply.tool_calls:
                if "order_id" in call["args"]:
                    update["order_id"] = str(call["args"]["order_id"]).lstrip("#")
            return update

        return agent

    def after_agent(state):
        calls = state["messages"][-1].tool_calls
        if not calls:
            return END
        if any(c["name"] in SENSITIVE for c in calls):
            return "prepare"
        return state["next_agent"] + "_tools"

    def answer_all(calls, chosen_id, text):
        """Every tool call needs a reply, even the ones we skip."""
        return [ToolMessage(text if c["id"] == chosen_id else "Skipped: one action at a time.",
                            tool_call_id=c["id"]) for c in calls]

    def prepare(state):
        calls = state["messages"][-1].tool_calls
        call = next(c for c in calls if c["name"] in SENSITIVE)
        name = call["name"]
        allowed = {t.name for t in tools[state["next_agent"]]}
        order = owned_order(store, call["args"].get("order_id", ""), state["customer_id"])
        check = cancel_problem if name == "cancel_order" else refund_problem
        problem = check(store, order) if name in allowed else "That action is not available to this agent."
        if problem:  # invalid requests never reach a human
            return {"messages": answer_all(calls, call["id"], f"Not allowed: {problem}"),
                    "pending_action": None, "approval_status": None}
        return {"approval_status": "pending", "pending_action": {
            "action": name, "order_id": order["order_id"], "customer_id": order["customer_id"],
            "item": order["item"], "amount": order["amount"],
            "reason": str(call["args"].get("reason", "")), "tool_call_id": call["id"]}}

    def approval(state):
        action = state["pending_action"]
        decision = interrupt(action)  # the graph stops here until a human resumes it
        approved = decision.get("approved") is True
        if not approved:
            result = f"A staff member REJECTED this request. Note: {decision.get('note') or 'none'}"
        else:
            order = owned_order(store, action["order_id"], state["customer_id"])
            if action["action"] == "cancel_order":
                done = store.cancel_order(order["order_id"])
                result = (f"Approved. Order {order['order_id']} is cancelled." if done
                          else f"Failed: {cancel_problem(store, order)}")
            else:
                problem = refund_problem(store, order)
                done = not problem and store.add_refund(order["order_id"], order["amount"], action["reason"])
                result = (f"Approved. Refund of Rs. {order['amount']} issued for order {order['order_id']}."
                          if done else f"Failed: {problem or 'already refunded.'}")
        calls = next(m for m in reversed(state["messages"]) if isinstance(m, AIMessage)).tool_calls
        # The app writes the outcome itself, so the customer always gets a confirmation
        # even if the model would have returned nothing or failed at this point.
        note = str(decision.get("note") or "").strip()
        reply = result if approved else (
            f"A staff member rejected your {action['action'].replace('_', ' ')} request "
            f"for order {action['order_id']}." + (f" Note: {note}" if note else ""))
        return {"messages": [*answer_all(calls, action["tool_call_id"], result), AIMessage(reply)],
                "approval_status": "approved" if approved else "rejected", "pending_action": None}

    g = StateGraph(SupportState)
    g.add_node("supervisor", supervisor)
    g.add_node("prepare", prepare)
    g.add_node("approval", approval)
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next_agent"], list(AGENTS))
    for name in AGENTS:
        g.add_node(name, make_agent(name))
        g.add_node(name + "_tools", ToolNode(tools[name]))
        g.add_conditional_edges(name, after_agent, [name + "_tools", "prepare", END])
        g.add_edge(name + "_tools", name)
    g.add_conditional_edges(
        "prepare", lambda s: "approval" if s["pending_action"] else s["next_agent"], ["approval", *AGENTS])
    g.add_edge("approval", END)
    return g.compile(checkpointer=checkpointer)
