"""The 10 backend tools exposed to the Gemini agent.

Every tool:
  * validates its input,
  * calls the real FastAPI backend over HTTP (no data is ever invented here),
  * never raises: it returns a dict that always contains ``success`` (bool).
    On failure the dict also has ``error_code`` and a human-readable ``error``.

The docstrings and type hints below are what the google-genai SDK turns into
the function-calling schema, so they are written for the model as well as for
developers.
"""
from __future__ import annotations

import logging
from typing import Any, Optional
from urllib.parse import quote

import requests

import config

logger = logging.getLogger(__name__)

#: Order statuses from which a customer may still cancel (mirrors the backend).
CANCELLABLE_STATUSES = frozenset({"pending", "confirmed", "processing"})

MAX_QUANTITY_PER_REQUEST = 100


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------
def _fail(error_code: str, error: str, **extra: Any) -> dict:
    return {"success": False, "error_code": error_code, "error": error, **extra}


def _as_int(value: Any, name: str) -> int:
    """Coerce ``value`` to int or raise ValueError (bools and 1.5 are rejected)."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a whole number")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.lstrip("-").isdigit():
            return int(text)
    raise ValueError(f"{name} must be a whole number")


def _positive_int(value: Any, name: str) -> tuple[Optional[int], Optional[dict]]:
    try:
        number = _as_int(value, name)
    except ValueError as exc:
        return None, _fail("invalid_argument", str(exc))
    if number <= 0:
        return None, _fail("invalid_argument", f"{name} must be greater than 0")
    return number, None


def _clean_text(value: Any, name: str, max_len: int = 300) -> tuple[Optional[str], Optional[dict]]:
    if not isinstance(value, str) or not value.strip():
        return None, _fail("invalid_argument", f"{name} must be a non-empty text value")
    text = value.strip()
    if len(text) > max_len:
        return None, _fail("invalid_argument", f"{name} is too long (max {max_len} characters)")
    return text, None


def _request(method: str, path: str, *, params: Optional[dict] = None, json: Optional[dict] = None) -> dict:
    """Call the backend and normalise the outcome.

    Returns ``{"success": True, "data": <parsed JSON>}`` or a ``_fail`` dict.
    """
    url = f"{config.backend_base_url()}{path}"
    try:
        response = requests.request(method, url, params=params, json=json, timeout=config.request_timeout())
    except requests.exceptions.ConnectionError:
        logger.error("Backend unreachable: %s %s", method, url)
        return _fail("backend_unavailable", "The store backend is not reachable right now.")
    except requests.exceptions.Timeout:
        logger.error("Backend timeout: %s %s", method, url)
        return _fail("backend_timeout", "The store backend took too long to respond.")
    except requests.exceptions.RequestException as exc:
        logger.error("Backend request error: %s", exc)
        return _fail("backend_error", "Unexpected error while contacting the store backend.")

    try:
        payload = response.json()
    except ValueError:
        payload = None

    if response.ok:
        return {"success": True, "data": payload}

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, list):  # FastAPI validation errors
            detail = "; ".join(str(d.get("msg", d)) if isinstance(d, dict) else str(d) for d in detail)
    else:
        detail = getattr(response, "text", "") or f"HTTP {response.status_code}"
    return _fail(f"http_{response.status_code}", str(detail), status_code=response.status_code)


def _product_view(p: dict) -> dict:
    stock = p.get("stock", 0)
    return {
        "product_id": p.get("id"),
        "name": p.get("name"),
        "description": p.get("description"),
        "price": p.get("price"),
        "stock": stock,
        "in_stock": bool(stock and stock > 0),
        "category_id": p.get("category_id"),
    }


def _cart_item_view(i: dict) -> dict:
    return {
        "item_id": i.get("id"),
        "product_id": i.get("product_id"),
        "product_name": i.get("product_name"),
        "unit_price": i.get("unit_price"),
        "quantity": i.get("quantity"),
        "subtotal": i.get("subtotal"),
    }


def _order_view(o: dict) -> dict:
    status = str(o.get("status", "")).lower()
    return {
        "order_id": o.get("id"),
        "customer_name": o.get("customer_name"),
        "status": o.get("status"),
        "total_price": o.get("total_price"),
        "shipping_address": o.get("shipping_address"),
        "can_be_cancelled": status in CANCELLABLE_STATUSES,
        "items": [
            {
                "product_id": it.get("product_id"),
                "product_name": it.get("product_name"),
                "unit_price": it.get("unit_price"),
                "quantity": it.get("quantity"),
                "subtotal": it.get("subtotal"),
            }
            for it in o.get("items", [])
        ],
    }


def _search_tokens(keyword: str) -> list[str]:
    irregular = {"mice": "mouse", "men": "man"}
    tokens: list[str] = []
    for raw in keyword.lower().split():
        tok = irregular.get(raw, raw)
        if len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
        if len(tok) >= 3 and tok not in tokens:
            tokens.append(tok)
    return tokens


# --------------------------------------------------------------------------
# Tool 1
# --------------------------------------------------------------------------
def list_categories() -> dict:
    """List every product category the store sells.

    Use this when the customer asks what the store offers or wants to browse
    by category. The returned ``category_id`` values can be passed to
    ``search_products``.

    Returns:
        dict: ``{"success": True, "count": int, "categories": [{"category_id", "name", "description"}]}``
        or ``{"success": False, "error_code", "error"}``.
    """
    result = _request("GET", "/categories")
    if not result["success"]:
        return result
    categories = [
        {"category_id": c.get("id"), "name": c.get("name"), "description": c.get("description")}
        for c in (result["data"] or [])
    ]
    return {"success": True, "count": len(categories), "categories": categories}


# --------------------------------------------------------------------------
# Tool 2
# --------------------------------------------------------------------------
def search_products(
    keyword: Optional[str] = None,
    category_id: Optional[int] = None,
    in_stock_only: bool = False,
) -> dict:
    """Search the catalog by product name and/or category.

    ALWAYS call this before claiming a product exists, quoting a price, or
    adding a product to the cart: it is the only source of product IDs,
    prices and stock levels.

    Args:
        keyword: Words from the product name in English (e.g. "keyboard",
            "gaming mouse"). Translate Arabic product words to English first.
            Leave empty to list all products. A category name (e.g. "audio")
            also works.
        category_id: Only return products of this category (from ``list_categories``).
        in_stock_only: If True, hide products whose stock is 0.

    Returns:
        dict: ``{"success": True, "count": int, "match_type": str, "products": [...]}``
        where each product has ``product_id, name, description, price, stock,
        in_stock, category_id``. ``match_type`` is ``all``, ``exact``,
        ``partial`` (some words of the keyword matched) or ``category``.
        ``count == 0`` means nothing was found. On failure:
        ``{"success": False, "error_code", "error"}``.
    """
    keyword_clean: Optional[str] = None
    if keyword is not None:
        if not isinstance(keyword, str):
            return _fail("invalid_argument", "keyword must be text")
        keyword_clean = keyword.strip()[:100] or None

    cat_id: Optional[int] = None
    if category_id is not None:
        cat_id, err = _positive_int(category_id, "category_id")
        if err:
            return err
    if not isinstance(in_stock_only, bool):
        return _fail("invalid_argument", "in_stock_only must be true or false")

    def query(search: Optional[str], category: Optional[int] = cat_id) -> dict:
        params: dict[str, Any] = {"limit": 100}
        if search:
            params["search"] = search
        if category is not None:
            params["category_id"] = category
        if in_stock_only:
            params["in_stock_only"] = "true"
        return _request("GET", "/products", params=params)

    result = query(keyword_clean)
    if not result["success"]:
        return result
    products = result["data"] or []
    match_type = "exact" if keyword_clean else "all"

    # Fallback 1: match on individual words ("gaming mice" -> "gaming", "mouse").
    if keyword_clean and not products:
        tokens = _search_tokens(keyword_clean)
        scored: dict[int, tuple[int, dict]] = {}
        for token in tokens:
            partial = query(token)
            if not partial["success"]:
                return partial
            for product in partial["data"] or []:
                score = sum(1 for t in tokens if t in str(product.get("name", "")).lower())
                scored[product["id"]] = (score, product)
        if scored:
            best = max(score for score, _ in scored.values())
            products = [p for score, p in scored.values() if score == best]
            match_type = "partial"

    # Fallback 2: the keyword is (part of) a category name ("audio").
    if keyword_clean and not products and cat_id is None:
        cats = _request("GET", "/categories")
        if cats["success"]:
            wanted = keyword_clean.lower()
            for category in cats["data"] or []:
                name = str(category.get("name", "")).lower()
                if name and (wanted in name or name in wanted):
                    by_cat = query(None, category.get("id"))
                    if by_cat["success"] and by_cat["data"]:
                        products.extend(by_cat["data"])
                        match_type = "category"

    views = [_product_view(p) for p in products]
    out: dict[str, Any] = {"success": True, "count": len(views), "match_type": match_type, "products": views}
    if not views:
        out["message"] = "No matching products were found."
    return out


# --------------------------------------------------------------------------
# Tool 3
# --------------------------------------------------------------------------
def get_product_details(product_id: int) -> dict:
    """Get the full details (description, price, live stock) of one product.

    Args:
        product_id: Numeric product ID obtained from ``search_products``.
            Never guess an ID.

    Returns:
        dict: ``{"success": True, "product": {...}}`` or an error dict
        (``http_404`` when the product does not exist).
    """
    pid, err = _positive_int(product_id, "product_id")
    if err:
        return err
    result = _request("GET", f"/products/{pid}")
    if not result["success"]:
        return result
    return {"success": True, "product": _product_view(result["data"])}


# --------------------------------------------------------------------------
# Tool 4
# --------------------------------------------------------------------------
def get_customer_cart(customer_name: str) -> dict:
    """Show the current shopping cart of a customer.

    Args:
        customer_name: The customer's WhatsApp ID (the session identity).

    Returns:
        dict: ``{"success": True, "customer_name", "is_empty", "total_items",
        "total_price", "items": [{"item_id", "product_id", "product_name",
        "unit_price", "quantity", "subtotal"}]}`` or an error dict.
    """
    name, err = _clean_text(customer_name, "customer_name", 100)
    if err:
        return err
    result = _request("GET", f"/cart/{quote(name, safe='')}")
    if not result["success"]:
        return result
    data = result["data"] or {}
    items = [_cart_item_view(i) for i in data.get("items", [])]
    return {
        "success": True,
        "customer_name": data.get("customer_name", name),
        "is_empty": len(items) == 0,
        "total_items": data.get("total_items", 0),
        "total_price": data.get("total_price", 0.0),
        "items": items,
    }


# --------------------------------------------------------------------------
# Tool 5
# --------------------------------------------------------------------------
def add_item_to_cart(customer_name: str, product_id: int, quantity: int = 1) -> dict:
    """Add a product to the customer's cart (quantities add up if already in the cart).

    The backend refuses unknown products and quantities above the current
    stock; relay such errors honestly to the customer.

    Args:
        customer_name: The customer's WhatsApp ID (the session identity).
        product_id: Product ID from ``search_products``. Never guess an ID.
        quantity: Units to add, a whole number from 1 to 100. Defaults to 1.

    Returns:
        dict: ``{"success": True, "cart_item": {...}}`` or an error dict
        (e.g. ``http_404`` product not found, ``http_400`` not enough stock).
    """
    name, err = _clean_text(customer_name, "customer_name", 100)
    if err:
        return err
    pid, err = _positive_int(product_id, "product_id")
    if err:
        return err
    qty, err = _positive_int(quantity, "quantity")
    if err:
        return err
    if qty > MAX_QUANTITY_PER_REQUEST:
        return _fail("invalid_argument", f"quantity cannot exceed {MAX_QUANTITY_PER_REQUEST} per request")

    result = _request("POST", "/cart/items", json={"customer_name": name, "product_id": pid, "quantity": qty})
    if not result["success"]:
        return result
    return {"success": True, "cart_item": _cart_item_view(result["data"])}


# --------------------------------------------------------------------------
# Tool 6
# --------------------------------------------------------------------------
def remove_cart_item(item_id: int) -> dict:
    """Remove one line from the cart.

    Args:
        item_id: The cart line ID (``item_id`` from ``get_customer_cart``).
            This is NOT the product ID.

    Returns:
        dict: ``{"success": True, "message": str}`` or an error dict
        (``http_404`` if the line does not exist).
    """
    iid, err = _positive_int(item_id, "item_id")
    if err:
        return err
    result = _request("DELETE", f"/cart/items/{iid}")
    if not result["success"]:
        return result
    return {"success": True, "removed_item_id": iid, "message": (result["data"] or {}).get("message", "Item removed")}


# --------------------------------------------------------------------------
# Tool 7
# --------------------------------------------------------------------------
def clear_customer_cart(customer_name: str) -> dict:
    """Remove every item from the customer's cart.

    Only use when the customer explicitly asks to empty the whole cart.

    Args:
        customer_name: The customer's WhatsApp ID (the session identity).

    Returns:
        dict: ``{"success": True, "message": str}`` or an error dict.
    """
    name, err = _clean_text(customer_name, "customer_name", 100)
    if err:
        return err
    result = _request("DELETE", f"/cart/{quote(name, safe='')}")
    if not result["success"]:
        return result
    return {"success": True, "message": (result["data"] or {}).get("message", "Cart cleared")}


# --------------------------------------------------------------------------
# Tool 8
# --------------------------------------------------------------------------
def checkout_cart(customer_name: str, shipping_address: str) -> dict:
    """Place an order for everything in the customer's cart.

    This permanently deducts stock and creates a real order ID. Only call it
    when the customer clearly asked to buy/checkout AND gave a shipping
    address, and only after every requested item was added successfully.

    Args:
        customer_name: The customer's WhatsApp ID (the session identity).
        shipping_address: Delivery address in the customer's own words
            (e.g. "Cairo - Maadi, Street 9, building 4").

    Returns:
        dict: ``{"success": True, "order": {"order_id", "status", "total_price",
        "shipping_address", "items": [...]}, "shipping_address_saved": bool}``
        or an error dict (``cart_empty``, ``http_400`` insufficient stock, ...).
    """
    name, err = _clean_text(customer_name, "customer_name", 100)
    if err:
        return err
    address, err = _clean_text(shipping_address, "shipping_address", 300)
    if err:
        return err
    if len(address) < 5:
        return _fail("invalid_argument", "shipping_address is too short to be a real address")

    cart = get_customer_cart(name)
    if not cart["success"]:
        return cart
    if cart["is_empty"]:
        return _fail("cart_empty", "The cart is empty, so there is nothing to check out.")

    result = _request(
        "POST",
        "/orders/checkout",
        json={"customer_name": name, "customer_phone": name, "shipping_address": address},
    )
    if not result["success"]:
        return result
    order = _order_view(result["data"])
    saved = bool(order.get("shipping_address"))
    out: dict[str, Any] = {"success": True, "order": order, "shipping_address_saved": saved}
    if not saved:
        out["warning"] = "The backend did not store the shipping address."
    return out


# --------------------------------------------------------------------------
# Tool 9
# --------------------------------------------------------------------------
def track_order(order_id: int) -> dict:
    """Look up the real status and contents of an order.

    Args:
        order_id: The numeric order number given by the customer.

    Returns:
        dict: ``{"success": True, "order": {"order_id", "status", "total_price",
        "shipping_address", "can_be_cancelled", "items": [...]}}`` or an error
        dict (``http_404`` if no such order).
    """
    oid, err = _positive_int(order_id, "order_id")
    if err:
        return err
    result = _request("GET", f"/orders/{oid}")
    if not result["success"]:
        return result
    return {"success": True, "order": _order_view(result["data"])}


# --------------------------------------------------------------------------
# Tool 10
# --------------------------------------------------------------------------
def cancel_order(order_id: int) -> dict:
    """Cancel an order that has not shipped yet and return its stock to the store.

    Only call when the customer explicitly asks to cancel. Orders that are
    already cancelled, shipped or delivered cannot be cancelled.

    Args:
        order_id: The numeric order number given by the customer.

    Returns:
        dict: ``{"success": True, "order": {...}, "stock_restored": True}`` or
        an error dict (``already_cancelled``, ``not_cancellable``, ``http_404``).
    """
    oid, err = _positive_int(order_id, "order_id")
    if err:
        return err

    current = track_order(oid)
    if not current["success"]:
        return current
    status = str(current["order"]["status"]).lower()
    if status == "cancelled":
        return _fail("already_cancelled", f"Order {oid} is already cancelled.", order=current["order"])
    if status not in CANCELLABLE_STATUSES:
        return _fail(
            "not_cancellable",
            f"Order {oid} cannot be cancelled because its status is '{current['order']['status']}'.",
            order=current["order"],
        )

    result = _request("PUT", f"/orders/{oid}/cancel")
    if not result["success"]:
        return result
    return {"success": True, "order": _order_view(result["data"]), "stock_restored": True}
