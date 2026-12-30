"""Synthetic customers and orders. Dates are relative to today so the demo never expires."""
from datetime import date, timedelta

CUSTOMERS = {"C001": "Ayesha Khan", "C002": "Bilal Ahmed", "C003": "Sana Malik"}

# order_id, customer_id, item, amount (Rs.), status, days since delivery, final_sale
_ORDERS = [
    ("1001", "C001", "Wireless headphones", 6500, "processing", None, False),
    ("1002", "C001", "Running shoes", 8200, "delivered", 5, False),
    ("1003", "C001", "Desk lamp", 2400, "delivered", 45, False),
    ("2001", "C002", "Backpack", 3900, "shipped", None, False),
    ("2002", "C002", "Smart watch", 12500, "processing", None, False),
    ("2003", "C002", "Clearance jacket", 4100, "delivered", 3, True),
    ("3001", "C003", "Blender", 7300, "delivered", 12, False),
    ("3002", "C003", "Water bottle", 1200, "processing", None, False),
]


def orders():
    return [
        {
            "order_id": o, "customer_id": c, "item": item, "amount": amount, "status": status,
            "delivered_on": None if days is None else (date.today() - timedelta(days=days)).isoformat(),
            "final_sale": final,
        }
        for o, c, item, amount, status, days, final in _ORDERS
    ]
