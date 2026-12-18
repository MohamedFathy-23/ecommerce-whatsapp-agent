"""Backend + tools + agent integration tests against a REAL temporary SQLite DB.

Needs: fastapi, sqlalchemy, httpx (see requirements.txt). Skipped automatically
when they are missing. No Gemini / WhatsApp / running server is needed: the tools'
HTTP calls are routed into FastAPI's in-process TestClient.
"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "backend")]

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    import sqlalchemy  # noqa: F401
    HAVE_DEPS = True
except ImportError:
    HAVE_DEPS = False

if HAVE_DEPS:
    _tmp = tempfile.mkdtemp()
    os.environ["DATABASE_URL"] = f"sqlite:///{os.path.join(_tmp, 'test.db')}"
    from fastapi.testclient import TestClient

    import database
    import main
    import models
    import seed_data
    import agent
    import tools


class _Resp:
    """Make an httpx response look like a requests response for tools.py."""
    def __init__(self, r):
        self._r = r
        self.status_code = r.status_code
        self.ok = r.is_success
        self.text = r.text

    def json(self):
        return self._r.json()


@unittest.skipUnless(HAVE_DEPS, "fastapi/sqlalchemy/httpx not installed")
class BackendIntegrationTest(unittest.TestCase):
    def setUp(self):
        models.Base.metadata.drop_all(bind=database.engine)
        models.Base.metadata.create_all(bind=database.engine)
        seed_data.seed()
        self.http = TestClient(main.app)

        def fake_request(method, url, params=None, json=None, timeout=None):
            path = url.replace(tools.config.backend_base_url(), "")
            return _Resp(self.http.request(method, path, params=params, json=json))

        p = patch("tools.requests.request", fake_request)
        p.start()
        self.addCleanup(p.stop)
        agent.customer_sessions.clear()

    # helpers
    def stock(self, pid):
        return self.http.get(f"/products/{pid}").json()["stock"]

    def buy(self, who, pid, qty, addr="Cairo - Maadi"):
        self.assertTrue(tools.add_item_to_cart(who, pid, qty)["success"])
        return tools.checkout_cart(who, addr)

    # --- endpoints -------------------------------------------------------------
    def test_categories_and_products(self):
        self.assertEqual(len(self.http.get("/categories").json()), 3)
        self.assertEqual(len(self.http.get("/products?in_stock_only=true").json()), 6)  # speaker has stock 0
        self.assertEqual(len(self.http.get("/products?search=mouse").json()), 1)

    def test_search_tool_on_real_data(self):
        r = tools.search_products(keyword="gaming mice")
        self.assertEqual([p["name"] for p in r["products"]], ["Wireless Gaming Mouse"])
        self.assertEqual(tools.search_products(keyword="flying carpet")["count"], 0)
        self.assertEqual(tools.get_product_details(9999)["error_code"], "http_404")

    # --- cart ----------------------------------------------------------------------
    def test_cart_flow_and_stock_limits(self):
        self.assertTrue(tools.add_item_to_cart("201", 1, 2)["success"])
        cart = tools.get_customer_cart("201")
        self.assertEqual(cart["total_items"], 2)
        self.assertAlmostEqual(cart["total_price"], 179.98, places=2)
        self.assertFalse(tools.add_item_to_cart("201", 3, 5)["success"])       # monitor stock is 4
        self.assertFalse(tools.add_item_to_cart("201", 7, 1)["success"])       # speaker out of stock
        self.assertEqual(tools.add_item_to_cart("201", 999, 1)["error_code"], "http_404")
        item_id = cart["items"][0]["item_id"]
        self.assertTrue(tools.remove_cart_item(item_id)["success"])
        self.assertTrue(tools.get_customer_cart("201")["is_empty"])
        tools.add_item_to_cart("201", 1, 1)
        self.assertTrue(tools.clear_customer_cart("201")["success"])
        self.assertTrue(tools.get_customer_cart("201")["is_empty"])

    def test_carts_are_per_customer(self):
        tools.add_item_to_cart("201", 1, 1)
        self.assertTrue(tools.get_customer_cart("202")["is_empty"])

    # --- checkout / inventory ----------------------------------------------------------
    def test_checkout_deducts_stock_saves_address_clears_cart(self):
        r = self.buy("201", 1, 2)
        self.assertTrue(r["success"])
        self.assertEqual(r["order"]["shipping_address"], "Cairo - Maadi")
        self.assertEqual(r["order"]["status"], "pending")
        self.assertEqual(self.stock(1), 10)
        self.assertTrue(tools.get_customer_cart("201")["is_empty"])
        self.assertEqual(tools.track_order(r["order"]["order_id"])["order"]["total_price"], 179.98)

    def test_empty_checkout_rejected(self):
        self.assertEqual(tools.checkout_cart("201", "Cairo - Maadi")["error_code"], "cart_empty")
        direct = self.http.post("/orders/checkout", json={"customer_name": "201"})
        self.assertEqual(direct.status_code, 400)

    def test_failed_checkout_rolls_back_everything(self):
        # both customers hold 3 of the 4 monitors in their carts (carts do not reserve stock)
        tools.add_item_to_cart("A", 3, 3)
        tools.add_item_to_cart("B", 3, 3)
        tools.add_item_to_cart("B", 1, 1)                  # B also has a keyboard
        self.assertTrue(tools.checkout_cart("A", "Cairo - Maadi")["success"])
        before_orders = len(self.http.get("/orders").json())
        r = tools.checkout_cart("B", "Cairo - Maadi")
        self.assertFalse(r["success"])
        self.assertEqual(self.stock(3), 1)                 # untouched by B
        self.assertEqual(self.stock(1), 12)                # keyboard NOT deducted (rolled back)
        self.assertEqual(len(self.http.get("/orders").json()), before_orders)
        self.assertEqual(tools.get_customer_cart("B")["total_items"], 4)   # cart kept

    # --- cancellation ------------------------------------------------------------------------
    def test_cancel_restores_stock_once(self):
        oid = self.buy("201", 1, 2)["order"]["order_id"]
        self.assertEqual(self.stock(1), 10)
        r = tools.cancel_order(oid)
        self.assertTrue(r["success"])
        self.assertEqual(r["order"]["status"], "cancelled")
        self.assertEqual(self.stock(1), 12)
        again = tools.cancel_order(oid)
        self.assertEqual(again["error_code"], "already_cancelled")
        self.assertEqual(self.stock(1), 12)                # no double restore
        # backend itself also refuses, even bypassing the tool
        self.assertEqual(self.http.put(f"/orders/{oid}/cancel").status_code, 400)
        self.assertEqual(self.stock(1), 12)

    def test_shipped_order_cannot_be_cancelled(self):
        oid = self.buy("201", 1, 1)["order"]["order_id"]
        self.assertEqual(self.http.patch(f"/orders/{oid}/status", json={"status": "shipped"}).status_code, 200)
        self.assertEqual(tools.cancel_order(oid)["error_code"], "not_cancellable")
        self.assertEqual(self.http.put(f"/orders/{oid}/cancel").status_code, 400)
        self.assertEqual(self.stock(1), 11)

    def test_invalid_orders(self):
        self.assertEqual(tools.track_order(104)["error_code"], "http_404")
        self.assertEqual(tools.cancel_order(104)["error_code"], "http_404")
        self.assertEqual(self.http.patch("/orders/1/status", json={"status": "bogus"}).status_code, 404)

    def test_invalid_status_value(self):
        oid = self.buy("201", 1, 1)["order"]["order_id"]
        self.assertEqual(self.http.patch(f"/orders/{oid}/status", json={"status": "bogus"}).status_code, 400)

    # --- agent (scripted Gemini) against the real backend ------------------------------------------
    def test_multi_tool_turn_end_to_end(self):
        from types import SimpleNamespace as NS

        def c(name, **a):
            return NS(name=name, args=a)

        def r(calls=None, text=None):
            parts = [NS(text=text, thought=False)] if text else []
            return NS(function_calls=calls or [], candidates=[NS(content=NS(parts=parts))], text=text)

        script = [
            r([c("search_products", keyword="Mechanical Keyboard"), c("search_products", keyword="Gaming Mouse")]),
            r([c("add_item_to_cart", customer_name="x", product_id=1, quantity=1),
               c("add_item_to_cart", customer_name="x", product_id=2, quantity=1)]),
            r([c("checkout_cart", customer_name="x", shipping_address="Cairo - Maadi")]),
            r(text="done"),
        ]

        class Chat:
            def send_message(self, parts):
                return script.pop(0)

        with patch("agent._text_part", lambda t: t), patch("agent._function_response_part", lambda n, res: (n, res)):
            ag = agent.ShopAgent(chat_factory=lambda cid: Chat())
            result = ag.chat("201", "keyboard + mouse, checkout to Cairo - Maadi")
        self.assertEqual(result.reply, "done")
        self.assertTrue(all(t["success"] for t in result.tool_calls))
        self.assertEqual(self.stock(1), 11)
        self.assertEqual(self.stock(2), 24)
        orders = self.http.get("/orders").json()
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0]["customer_name"], "201")
        self.assertAlmostEqual(orders[0]["total_price"], 139.98, places=2)


if __name__ == "__main__":
    unittest.main()
