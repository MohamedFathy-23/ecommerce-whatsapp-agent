"""Unit tests for the 10 tools with the HTTP layer mocked (no server needed)."""
import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import requests  # noqa: E402

import tools  # noqa: E402


class FakeResponse:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text
        self.ok = 200 <= status < 300

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def router(routes):
    """routes: {(METHOD, path): FakeResponse | callable(params, json)->FakeResponse}"""
    calls = []

    def fake(method, url, params=None, json=None, timeout=None):
        path = url.split("://", 1)[1].split("/", 1)[1]
        path = "/" + path
        calls.append((method, path, params, json))
        handler = routes.get((method, path))
        if handler is None:
            return FakeResponse(404, {"detail": "Not found"})
        return handler(params, json) if callable(handler) else handler

    fake.calls = calls
    return fake


KEYBOARD = {"id": 1, "name": "Mechanical Keyboard", "description": "RGB", "price": 89.99, "stock": 12, "category_id": 1}
MOUSE = {"id": 2, "name": "Wireless Gaming Mouse", "description": "x", "price": 49.99, "stock": 25, "category_id": 1}
ORDER = {"id": 104, "customer_name": "201", "customer_phone": "201", "shipping_address": "Cairo - Maadi",
         "total_price": 139.98, "status": "pending",
         "items": [{"id": 1, "product_id": 1, "product_name": "Mechanical Keyboard", "unit_price": 89.99, "quantity": 1, "subtotal": 89.99}]}


class ToolsTest(unittest.TestCase):
    def run_with(self, routes):
        fake = router(routes)
        patcher = patch("tools.requests.request", fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake

    # 1
    def test_list_categories(self):
        self.run_with({("GET", "/categories"): FakeResponse(200, [{"id": 1, "name": "Audio", "description": "d"}])})
        r = tools.list_categories()
        self.assertTrue(r["success"])
        self.assertEqual(r["categories"][0]["name"], "Audio")

    # 2
    def test_search_exact(self):
        fake = self.run_with({("GET", "/products"): FakeResponse(200, [KEYBOARD])})
        r = tools.search_products(keyword="keyboard", in_stock_only=True)
        self.assertEqual(r["count"], 1)
        self.assertEqual(r["match_type"], "exact")
        self.assertEqual(fake.calls[0][2]["search"], "keyboard")
        self.assertEqual(fake.calls[0][2]["in_stock_only"], "true")

    def test_search_plural_fallback_picks_best_match(self):
        def products(params, _):
            s = params.get("search")
            if s in ("gaming mice",):
                return FakeResponse(200, [])
            if s == "gaming":
                return FakeResponse(200, [MOUSE, {"id": 3, "name": "Gaming Monitor 27-inch", "price": 1, "stock": 1, "category_id": 1}])
            if s == "mouse":
                return FakeResponse(200, [MOUSE])
            return FakeResponse(200, [])
        self.run_with({("GET", "/products"): products})
        r = tools.search_products(keyword="gaming mice")
        self.assertEqual(r["match_type"], "partial")
        self.assertEqual([p["name"] for p in r["products"]], ["Wireless Gaming Mouse"])

    def test_search_category_fallback(self):
        def products(params, _):
            if params.get("category_id") == 3:
                return FakeResponse(200, [{"id": 6, "name": "Headphones", "price": 1, "stock": 1, "category_id": 3}])
            return FakeResponse(200, [])
        self.run_with({("GET", "/products"): products,
                       ("GET", "/categories"): FakeResponse(200, [{"id": 3, "name": "Audio"}])})
        r = tools.search_products(keyword="audio")
        self.assertEqual(r["match_type"], "category")
        self.assertEqual(r["count"], 1)

    def test_search_not_found_is_success_with_zero(self):
        self.run_with({("GET", "/products"): FakeResponse(200, []), ("GET", "/categories"): FakeResponse(200, [])})
        r = tools.search_products(keyword="flying carpet")
        self.assertTrue(r["success"])
        self.assertEqual(r["count"], 0)

    def test_search_invalid_args(self):
        self.assertEqual(tools.search_products(category_id="abc")["error_code"], "invalid_argument")
        self.assertEqual(tools.search_products(in_stock_only="yes")["error_code"], "invalid_argument")

    # 3
    def test_product_details_and_invalid_id(self):
        self.run_with({("GET", "/products/1"): FakeResponse(200, KEYBOARD)})
        self.assertEqual(tools.get_product_details(1)["product"]["stock"], 12)
        self.assertEqual(tools.get_product_details(0)["error_code"], "invalid_argument")
        self.assertEqual(tools.get_product_details("x")["error_code"], "invalid_argument")
        self.assertEqual(tools.get_product_details(True)["error_code"], "invalid_argument")
        self.assertEqual(tools.get_product_details(99)["error_code"], "http_404")

    # 4
    def test_get_cart(self):
        cart = {"customer_name": "201", "items": [{"id": 5, "product_id": 1, "product_name": "K", "unit_price": 2.0,
                                                     "quantity": 2, "subtotal": 4.0}], "total_items": 2, "total_price": 4.0}
        fake = self.run_with({("GET", "/cart/201"): FakeResponse(200, cart)})
        r = tools.get_customer_cart("201")
        self.assertFalse(r["is_empty"])
        self.assertEqual(r["items"][0]["item_id"], 5)
        self.assertEqual(fake.calls[0][1], "/cart/201")

    def test_cart_name_is_url_quoted(self):
        fake = self.run_with({})
        tools.get_customer_cart("a b/c")
        self.assertEqual(fake.calls[0][1], "/cart/a%20b%2Fc")

    # 5
    def test_add_item(self):
        fake = self.run_with({("POST", "/cart/items"): FakeResponse(201, {"id": 7, "customer_name": "201", "product_id": 1,
                              "product_name": "K", "unit_price": 1.0, "quantity": 2, "subtotal": 2.0})})
        r = tools.add_item_to_cart("201", 1, 2)
        self.assertTrue(r["success"])
        self.assertEqual(fake.calls[0][3], {"customer_name": "201", "product_id": 1, "quantity": 2})

    def test_add_item_validation_and_backend_errors(self):
        self.assertEqual(tools.add_item_to_cart("201", 1, 0)["error_code"], "invalid_argument")
        self.assertEqual(tools.add_item_to_cart("201", 1, -3)["error_code"], "invalid_argument")
        self.assertEqual(tools.add_item_to_cart("201", 1, 1.5)["error_code"], "invalid_argument")
        self.assertEqual(tools.add_item_to_cart("201", 1, 1000)["error_code"], "invalid_argument")
        self.assertEqual(tools.add_item_to_cart("", 1, 1)["error_code"], "invalid_argument")
        self.assertEqual(tools.add_item_to_cart("201", "abc", 1)["error_code"], "invalid_argument")
        self.run_with({("POST", "/cart/items"): FakeResponse(400, {"detail": "Not enough stock available. Current stock: 0"})})
        r = tools.add_item_to_cart("201", 1, 1)
        self.assertFalse(r["success"])
        self.assertIn("stock", r["error"])

    def test_float_integral_quantity_is_accepted(self):
        self.run_with({("POST", "/cart/items"): FakeResponse(201, {"id": 1, "product_id": 1, "quantity": 2})})
        self.assertTrue(tools.add_item_to_cart("201", 1.0, 2.0)["success"])

    # 6
    def test_remove_item(self):
        self.run_with({("DELETE", "/cart/items/5"): FakeResponse(200, {"message": "Item removed from cart"})})
        self.assertTrue(tools.remove_cart_item(5)["success"])
        self.assertEqual(tools.remove_cart_item(6)["error_code"], "http_404")
        self.assertEqual(tools.remove_cart_item(-1)["error_code"], "invalid_argument")

    # 7
    def test_clear_cart(self):
        self.run_with({("DELETE", "/cart/201"): FakeResponse(200, {"message": "Cart for 201 cleared successfully"})})
        self.assertTrue(tools.clear_customer_cart("201")["success"])
        self.assertEqual(tools.clear_customer_cart("  ")["error_code"], "invalid_argument")

    # 8
    def test_checkout_success_sends_address(self):
        cart = {"customer_name": "201", "items": [{"id": 1, "product_id": 1}], "total_items": 1, "total_price": 1}
        fake = self.run_with({("GET", "/cart/201"): FakeResponse(200, cart), ("POST", "/orders/checkout"): FakeResponse(201, ORDER)})
        r = tools.checkout_cart("201", "Cairo - Maadi")
        self.assertTrue(r["success"])
        self.assertEqual(r["order"]["order_id"], 104)
        self.assertTrue(r["shipping_address_saved"])
        self.assertEqual(fake.calls[-1][3]["shipping_address"], "Cairo - Maadi")

    def test_checkout_empty_cart_and_bad_address(self):
        empty = {"customer_name": "201", "items": [], "total_items": 0, "total_price": 0}
        fake = self.run_with({("GET", "/cart/201"): FakeResponse(200, empty)})
        self.assertEqual(tools.checkout_cart("201", "Cairo - Maadi")["error_code"], "cart_empty")
        self.assertEqual([c for c in fake.calls if c[0] == "POST"], [])  # never hit checkout
        self.assertEqual(tools.checkout_cart("201", "")["error_code"], "invalid_argument")
        self.assertEqual(tools.checkout_cart("201", "ab")["error_code"], "invalid_argument")

    def test_checkout_warns_when_backend_drops_address(self):
        no_addr = dict(ORDER, shipping_address=None)
        cart = {"customer_name": "201", "items": [{"id": 1, "product_id": 1}], "total_items": 1, "total_price": 1}
        self.run_with({("GET", "/cart/201"): FakeResponse(200, cart), ("POST", "/orders/checkout"): FakeResponse(201, no_addr)})
        r = tools.checkout_cart("201", "Cairo - Maadi")
        self.assertFalse(r["shipping_address_saved"])
        self.assertIn("warning", r)

    def test_checkout_failure_passthrough(self):
        cart = {"customer_name": "201", "items": [{"id": 1, "product_id": 1}], "total_items": 1, "total_price": 1}
        self.run_with({("GET", "/cart/201"): FakeResponse(200, cart),
                       ("POST", "/orders/checkout"): FakeResponse(400, {"detail": "Cannot checkout: 'X' has only 0 items left in stock."})})
        r = tools.checkout_cart("201", "Cairo - Maadi")
        self.assertFalse(r["success"])
        self.assertIn("only 0", r["error"])

    # 9
    def test_track_order(self):
        self.run_with({("GET", "/orders/104"): FakeResponse(200, ORDER)})
        r = tools.track_order(104)
        self.assertEqual(r["order"]["status"], "pending")
        self.assertTrue(r["order"]["can_be_cancelled"])
        self.assertEqual(tools.track_order(9999)["error_code"], "http_404")
        self.assertEqual(tools.track_order("abc")["error_code"], "invalid_argument")

    # 10
    def test_cancel_order_success(self):
        cancelled = dict(ORDER, status="cancelled")
        self.run_with({("GET", "/orders/104"): FakeResponse(200, ORDER), ("PUT", "/orders/104/cancel"): FakeResponse(200, cancelled)})
        r = tools.cancel_order(104)
        self.assertTrue(r["success"])
        self.assertEqual(r["order"]["status"], "cancelled")

    def test_cancel_already_cancelled_and_non_cancellable(self):
        fake = self.run_with({("GET", "/orders/1"): FakeResponse(200, dict(ORDER, id=1, status="cancelled")),
                              ("GET", "/orders/2"): FakeResponse(200, dict(ORDER, id=2, status="shipped"))})
        self.assertEqual(tools.cancel_order(1)["error_code"], "already_cancelled")
        self.assertEqual(tools.cancel_order(2)["error_code"], "not_cancellable")
        self.assertEqual([c for c in fake.calls if c[0] == "PUT"], [])
        self.assertEqual(tools.cancel_order(77)["error_code"], "http_404")

    # infrastructure failures
    def test_backend_down_and_timeout(self):
        with patch("tools.requests.request", side_effect=requests.exceptions.ConnectionError()):
            self.assertEqual(tools.list_categories()["error_code"], "backend_unavailable")
        with patch("tools.requests.request", side_effect=requests.exceptions.Timeout()):
            self.assertEqual(tools.track_order(1)["error_code"], "backend_timeout")

    def test_every_tool_has_docstring_and_hints(self):
        import agent
        self.assertEqual(len(agent.TOOLS), 10)
        for fn in agent.TOOLS:
            self.assertTrue(fn.__doc__ and len(fn.__doc__) > 80, fn.__name__)
            self.assertTrue(fn.__annotations__, fn.__name__)


if __name__ == "__main__":
    unittest.main()
