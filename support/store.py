"""Business data. SQLite for local runs, Redis for the deployed app (same methods)."""
import json
import sqlite3
import threading
from contextlib import contextmanager

from . import seed


class SqliteStore:
    def __init__(self, path):
        self.path = str(path)
        self._locks, self._guard = {}, threading.Lock()
        with self._db() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS orders(order_id TEXT PRIMARY KEY, customer_id TEXT, item TEXT,
                    amount INTEGER, status TEXT, delivered_on TEXT, final_sale INTEGER);
                CREATE TABLE IF NOT EXISTS refunds(order_id TEXT PRIMARY KEY, amount INTEGER, reason TEXT);
                CREATE TABLE IF NOT EXISTS pending(thread_id TEXT PRIMARY KEY, details TEXT);
            """)
            for o in seed.orders():
                db.execute("INSERT OR IGNORE INTO orders VALUES (:order_id,:customer_id,:item,:amount,"
                           ":status,:delivered_on,:final_sale)", o)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def get_order(self, order_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
        return None if row is None else {**dict(row), "final_sale": bool(row["final_sale"])}

    def list_orders(self, customer_id):
        with self._db() as db:
            ids = db.execute("SELECT order_id FROM orders WHERE customer_id=? ORDER BY order_id",
                             (customer_id,)).fetchall()
        return [self.get_order(r["order_id"]) for r in ids]

    def add_order(self, order):
        """Saves a new order under the next free number and returns that number."""
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute("SELECT MAX(CAST(order_id AS INTEGER)) FROM orders").fetchone()[0] or 1000
            order = {**order, "order_id": str(last + 1)}
            db.execute("INSERT INTO orders VALUES (:order_id,:customer_id,:item,:amount,"
                       ":status,:delivered_on,:final_sale)", order)
        return order["order_id"]

    def cancel_order(self, order_id):
        """Returns True only for the call that actually changed the order."""
        with self._db() as db:
            cur = db.execute("UPDATE orders SET status='cancelled' WHERE order_id=? AND status='processing'",
                             (order_id,))
        return cur.rowcount == 1

    def get_refund(self, order_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM refunds WHERE order_id=?", (order_id,)).fetchone()
        return None if row is None else dict(row)

    def add_refund(self, order_id, amount, reason):
        with self._db() as db:
            cur = db.execute("INSERT OR IGNORE INTO refunds VALUES (?,?,?)", (order_id, amount, reason))
        return cur.rowcount == 1

    def set_pending(self, thread_id, details):
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO pending VALUES (?,?)", (thread_id, json.dumps(details)))

    def clear_pending(self, thread_id):
        with self._db() as db:
            db.execute("DELETE FROM pending WHERE thread_id=?", (thread_id,))

    def list_pending(self):
        with self._db() as db:
            rows = db.execute("SELECT * FROM pending").fetchall()
        return {r["thread_id"]: json.loads(r["details"]) for r in rows}

    @contextmanager
    def lock(self, key):
        """One request at a time per conversation (single local process)."""
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            yield


class RedisStore:
    def __init__(self, url):
        import redis

        self.r = redis.Redis.from_url(url, decode_responses=True)
        for o in seed.orders():
            self.r.hsetnx("support:orders", o["order_id"], json.dumps(o))

    def get_order(self, order_id):
        raw = self.r.hget("support:orders", order_id)
        if raw is None:
            return None
        order = json.loads(raw)
        if self.r.sismember("support:cancelled", order_id):
            order["status"] = "cancelled"
        return order

    def list_orders(self, customer_id):
        ids = sorted(self.r.hkeys("support:orders"))
        return [o for o in map(self.get_order, ids) if o["customer_id"] == customer_id]

    def add_order(self, order):
        number = max((int(i) for i in self.r.hkeys("support:orders")), default=1000) + 1
        while not self.r.hsetnx("support:orders", str(number), json.dumps({**order, "order_id": str(number)})):
            number += 1
        return str(number)

    def cancel_order(self, order_id):
        order = self.get_order(order_id)
        if not order or order["status"] != "processing":
            return False
        return self.r.sadd("support:cancelled", order_id) == 1

    def get_refund(self, order_id):
        raw = self.r.hget("support:refunds", order_id)
        return None if raw is None else json.loads(raw)

    def add_refund(self, order_id, amount, reason):
        record = {"order_id": order_id, "amount": amount, "reason": reason}
        return bool(self.r.hsetnx("support:refunds", order_id, json.dumps(record)))

    def set_pending(self, thread_id, details):
        self.r.hset("support:pending", thread_id, json.dumps(details))

    def clear_pending(self, thread_id):
        self.r.hdel("support:pending", thread_id)

    def list_pending(self):
        return {k: json.loads(v) for k, v in self.r.hgetall("support:pending").items()}

    @contextmanager
    def lock(self, key):
        with self.r.lock(f"support:lock:{key}", timeout=120, blocking_timeout=60):
            yield
