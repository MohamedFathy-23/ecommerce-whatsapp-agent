"""Agent logic tests with a scripted fake Gemini chat and fake tools (no network)."""
import os
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import agent  # noqa: E402


def call(name, **args):
    return NS(name=name, args=args)


def resp(calls=None, text=None):
    parts = [NS(text=text, thought=False)] if text else []
    return NS(function_calls=calls or [], candidates=[NS(content=NS(parts=parts))], text=text)


class FakeChat:
    """Replays scripted responses and records everything sent to it."""
    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    def send_message(self, parts):
        self.sent.append(parts)
        nxt = self.script.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


def fake_parts():
    return (patch("agent._text_part", lambda t: ("text", t)),
            patch("agent._function_response_part", lambda n, r: ("fn", n, r)))


class AgentTest(unittest.TestCase):
    def setUp(self):
        agent.customer_sessions.clear()
        self.log = []
        for p in fake_parts():
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(agent.customer_sessions.clear)

    def make_tools(self, overrides=None):
        def rec(name, result):
            def fn(**kw):
                self.log.append((name, kw))
                return result(kw) if callable(result) else result
            return fn
        base = {
            "list_categories": {"success": True, "categories": []},
            "search_products": lambda kw: {"success": True, "count": 1, "products": [
                {"product_id": 1 if "keyboard" in kw["keyword"].lower() else 2, "name": kw["keyword"], "price": 10.0, "stock": 5}]},
            "get_product_details": {"success": True},
            "get_customer_cart": {"success": True, "items": [{"item_id": 5}], "is_empty": False},
            "add_item_to_cart": {"success": True, "cart_item": {}},
            "remove_cart_item": {"success": True},
            "clear_customer_cart": {"success": True},
            "checkout_cart": {"success": True, "order": {"order_id": 104}},
            "track_order": lambda kw: {"success": True, "order": {"order_id": kw["order_id"], "customer_name": "201", "status": "pending"}},
            "cancel_order": {"success": True, "order": {"status": "cancelled"}},
        }
        base.update(overrides or {})
        return {n: rec(n, r) for n, r in base.items()}

    def agent_with(self, chats, tool_overrides=None):
        """chats: dict customer_id -> FakeChat"""
        registry = self.make_tools(tool_overrides)
        p = patch.dict(agent.TOOL_REGISTRY, registry)
        p.start()
        self.addCleanup(p.stop)
        return agent.ShopAgent(chat_factory=lambda cid: chats[cid])

    # --- multi-tool calling (acceptance test 3) -------------------------------
    def test_multi_tool_single_turn_in_order(self):
        chat = FakeChat([
            resp([call("search_products", keyword="Mechanical Keyboard"), call("search_products", keyword="Gaming Mouse")]),
            resp([call("add_item_to_cart", customer_name="WRONG", product_id=1, quantity=1),
                  call("add_item_to_cart", customer_name="WRONG", product_id=2, quantity=1)]),
            resp([call("checkout_cart", customer_name="WRONG", shipping_address="Cairo - Maadi")]),
            resp(text="Order *#104* confirmed"),
        ])
        ag = self.agent_with({"201": chat})
        result = ag.chat("201", "check keyboard and mouse, add one each, checkout to Cairo - Maadi")
        self.assertEqual(result.reply, "Order *#104* confirmed")
        self.assertEqual([n for n, _ in self.log],
                         ["search_products", "search_products", "add_item_to_cart", "add_item_to_cart", "checkout_cart"])
        # identity forced to the session id, never the model's value
        for name, kw in self.log:
            if "customer_name" in kw:
                self.assertEqual(kw["customer_name"], "201")
        self.assertEqual(len(result.tool_calls), 5)

    def test_checkout_blocked_when_add_failed(self):
        chat = FakeChat([
            resp([call("add_item_to_cart", customer_name="x", product_id=3, quantity=9),
                  call("checkout_cart", customer_name="x", shipping_address="Cairo - Maadi")]),
            resp(text="Could not add item"),
        ])
        ag = self.agent_with({"201": chat}, {"add_item_to_cart": {"success": False, "error_code": "http_400", "error": "Not enough stock"}})
        result = ag.chat("201", "buy 9 monitors")
        self.assertNotIn("checkout_cart", [n for n, _ in self.log])
        sent_back = chat.sent[1]
        self.assertEqual(sent_back[1][2]["error_code"], "blocked_previous_step_failed")
        self.assertEqual(result.reply, "Could not add item")

    # --- loop safety -----------------------------------------------------------
    def test_infinite_tool_loop_is_stopped(self):
        chat = FakeChat([resp([call("list_categories")]) for _ in range(agent.MAX_TOOL_ROUNDS + 3)])
        ag = self.agent_with({"201": chat})
        self.assertEqual(ag.handle_message("201", "hi"), agent.LIMIT_EN)
        agent.customer_sessions.clear()
        ag._chat_factory = lambda cid: FakeChat([resp([call("list_categories")]) for _ in range(agent.MAX_TOOL_ROUNDS + 3)])
        self.assertEqual(ag.handle_message("201", "مرحبا"), agent.LIMIT_AR)

    def test_too_many_calls_in_one_turn(self):
        many = [call("list_categories") for _ in range(agent.MAX_CALLS_PER_TURN + 2)]
        chat = FakeChat([resp(many), resp(text="done")])
        ag = self.agent_with({"201": chat})
        result = ag.chat("201", "go")
        self.assertEqual(len(self.log), agent.MAX_CALLS_PER_TURN)
        self.assertEqual(result.reply, "done")

    # --- invalid / unknown tools --------------------------------------------------
    def test_unknown_tool_and_bad_arguments(self):
        chat = FakeChat([resp([call("drop_database"), call("track_order", bogus=1)]), resp(text="ok")])
        ag = self.agent_with({"201": chat}, {"track_order": None})
        # real signature check: replace registry entry with the real function for bad-args case
        with patch.dict(agent.TOOL_REGISTRY, {"track_order": agent.tools.track_order}):
            ag.chat("201", "x")
        results = [p[2] for p in chat.sent[1]]
        self.assertEqual(results[0]["error_code"], "unknown_tool")
        self.assertEqual(results[1]["error_code"], "invalid_arguments")

    def test_tool_crash_does_not_crash_turn(self):
        def boom(kw):
            raise RuntimeError("db exploded")
        chat = FakeChat([resp([call("list_categories")]), resp(text="sorry")])
        ag = self.agent_with({"201": chat}, {"list_categories": boom})
        result = ag.chat("201", "x")
        self.assertEqual(chat.sent[1][0][2]["error_code"], "tool_error")
        self.assertEqual(result.reply, "sorry")

    # --- Gemini failures --------------------------------------------------------------
    def test_gemini_failure_returns_language_matched_fallback(self):
        with patch("agent.time.sleep"):
            chat = FakeChat([RuntimeError("503"), RuntimeError("503")])
            ag = self.agent_with({"201": chat})
            self.assertEqual(ag.handle_message("201", "show me keyboards"), agent.FALLBACK_EN)
            chat = FakeChat([RuntimeError("503"), RuntimeError("503")])
            agent.customer_sessions.clear()
            ag = self.agent_with({"201": chat})
            self.assertEqual(ag.handle_message("201", "عايز كيبورد"), agent.FALLBACK_AR)

    def test_gemini_retry_succeeds(self):
        with patch("agent.time.sleep"):
            chat = FakeChat([RuntimeError("429"), resp(text="hello")])
            ag = self.agent_with({"201": chat})
            self.assertEqual(ag.handle_message("201", "hi"), "hello")

    def test_missing_api_key_is_handled(self):
        with patch("config.gemini_api_key", return_value=""):
            ag = agent.ShopAgent()  # default factory -> GeminiUnavailable
            self.assertEqual(ag.handle_message("201", "hi"), agent.FALLBACK_EN)

    # --- sessions & isolation (acceptance test 6) ----------------------------------------
    def test_sessions_are_isolated(self):
        c1 = FakeChat([resp(text="one")])
        c2 = FakeChat([resp(text="two")])
        ag = self.agent_with({"201": c1, "202": c2})
        self.assertEqual(ag.handle_message("201", "hi"), "one")
        self.assertEqual(ag.handle_message("202", "hi"), "two")
        self.assertIsNot(agent.customer_sessions["201"], agent.customer_sessions["202"])
        self.assertEqual(len(c1.sent), 1)
        self.assertEqual(len(c2.sent), 1)

    def test_cannot_track_or_cancel_other_customers_order(self):
        chat = FakeChat([resp([call("track_order", order_id=104), call("cancel_order", order_id=104)]), resp(text="not found")])
        ag = self.agent_with({"202": chat})  # order 104 belongs to "201"
        ag.chat("202", "cancel 104")
        out = [p[2] for p in chat.sent[1]]
        self.assertEqual(out[0]["error_code"], "order_not_found")
        self.assertEqual(out[1]["error_code"], "order_not_found")
        self.assertNotIn("cancel_order", [n for n, _ in self.log])

    def test_owner_can_cancel_own_order(self):
        chat = FakeChat([resp([call("cancel_order", order_id=104)]), resp(text="cancelled")])
        ag = self.agent_with({"201": chat})
        ag.chat("201", "cancel 104")
        self.assertIn("cancel_order", [n for n, _ in self.log])

    def test_cannot_remove_other_customers_cart_line(self):
        chat = FakeChat([resp([call("remove_cart_item", item_id=99)]), resp(text="no")])
        ag = self.agent_with({"201": chat})  # cart only holds item 5
        ag.chat("201", "remove 99")
        self.assertEqual(chat.sent[1][0][2]["error_code"], "cart_item_not_found")
        self.assertNotIn("remove_cart_item", [n for n, _ in self.log])

    def test_concurrent_customers(self):
        import threading
        chats = {str(i): FakeChat([resp(text=f"r{i}")]) for i in range(10)}
        ag = self.agent_with(chats)
        out = {}
        def work(i):
            out[i] = ag.handle_message(str(i), "hi")
        threads = [threading.Thread(target=work, args=(i,)) for i in range(10)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(out, {i: f"r{i}" for i in range(10)})

    # --- language / prompt -------------------------------------------------------------------
    def test_arabic_detection_and_prompt_rules(self):
        self.assertTrue(agent.is_arabic("عايز ماوس"))
        self.assertFalse(agent.is_arabic("I want a mouse"))
        prompt = agent.build_system_prompt("201")
        self.assertIn("201", prompt)
        self.assertIn("ZERO HALLUCINATION", prompt)
        self.assertIn("Arabic -> Arabic", prompt)

    def test_arabic_message_passes_through_unchanged(self):
        chat = FakeChat([resp(text="تمت الإضافة")])
        ag = self.agent_with({"201": chat})
        msg = "عايز أعرف المنتجات المتاحة عندكم وأضيف ماوس للسلة."
        self.assertEqual(ag.handle_message("201", msg), "تمت الإضافة")
        self.assertEqual(chat.sent[0][0], ("text", msg))

    def test_empty_message(self):
        ag = self.agent_with({})
        self.assertEqual(ag.handle_message("201", "   "), agent.FALLBACK_EN)


if __name__ == "__main__":
    unittest.main()
