"""
shopify_service.py — Shopify order lookups (Admin GraphQL API), order-status
message formatting, and storefront cart operations.
"""

import logging
import requests
from config import Config

logger = logging.getLogger(__name__)

SHOPIFY_STORE = Config.SHOPIFY_STORE
STOREFRONT_TOKEN = Config.STOREFRONT_ACCESS_TOKEN


# ===========================================================================
# SHOPIFY ORDER LOOKUP
# ===========================================================================

def lookup_shopify_orders_graphql(customer_email: str) -> dict:
    """
    Shopify GraphQL order lookup by email only.
    Price confirmation is handled separately in the chat() handler.
    """
    import requests

    try:
        admin_token = Config.ACCESS_TOKEN
        store = Config.SHOPIFY_STORE

        url = f"https://{store}/admin/api/2023-10/graphql.json"

        user_email = (customer_email or "").strip().lower()

        query = """
query ($queryString: String!) {
  orders(first: 10, query: $queryString, sortKey: CREATED_AT, reverse: true) {
    edges {
      node {
        id
        name
        createdAt
        displayFinancialStatus
        displayFulfillmentStatus
        email

        subtotalPriceSet {
          shopMoney { amount currencyCode }
        }
        totalPriceSet {
          shopMoney { amount currencyCode }
        }

        confirmationNumber

        lineItems(first: 10) {
          edges {
            node {
              name
              quantity
              sku
              originalUnitPriceSet {
                shopMoney { amount }
              }
            }
          }
        }

        fulfillments {
          trackingInfo {
            number
            url
            company
          }
        }
      }
    }
  }
}
"""

        variables = {
            "queryString": f"email:{user_email}"
        }

        headers = {
            "X-Shopify-Access-Token": admin_token,
            "Content-Type": "application/json",
        }

        res = requests.post(
            url,
            json={"query": query, "variables": variables},
            headers=headers,
            timeout=8
        )

        if res.status_code == 401:
            return {"found": False, "orders": [], "error": "Shopify authentication failed."}

        if res.status_code != 200:
            return {"found": False, "orders": [], "error": f"GraphQL error {res.status_code}"}

        data = res.json()

        if "errors" in data:
            return {"found": False, "orders": [], "error": str(data["errors"])}

        edges = data.get("data", {}).get("orders", {}).get("edges", [])
        raw_orders = [e["node"] for e in edges]

        matched_orders = [
            o for o in raw_orders
            if (o.get("email") or o.get("contactEmail") or "").lower() == user_email
        ]

        simplified = []

        for o in matched_orders:
            subtotal = o.get("subtotalPriceSet", {}).get("shopMoney", {})
            total = o.get("totalPriceSet", {}).get("shopMoney", {})

            currency = total.get("currencyCode", "USD")
            symbol_map = {
                "USD": "$", "INR": "₹", "GBP": "£",
                "EUR": "€", "CAD": "CA$", "AUD": "A$"
            }

            tracking = []
            for f in o.get("fulfillments", []):
                for t in f.get("trackingInfo", []):
                    tracking.append({
                        "tracking_number": t.get("number"),
                        "tracking_url": t.get("url"),
                        "company": t.get("company"),
                    })

            simplified.append({
                "order_number": o.get("name"),
                "confirmation_number": o.get("confirmationNumber"),
                "created_at": o.get("createdAt", "")[:10],

                "financial_status": o.get("displayFinancialStatus"),
                "fulfillment_status": o.get("displayFulfillmentStatus"),

                "subtotal_price": subtotal.get("amount"),
                "total_price": total.get("amount"),

                "currency": currency,
                "currency_symbol": symbol_map.get(currency, currency + " "),

                "line_items": [
                    {
                        "name": li["node"]["name"],
                        "quantity": li["node"]["quantity"],
                        "sku": li["node"]["sku"],
                        "price": li["node"]["originalUnitPriceSet"]["shopMoney"]["amount"],
                    }
                    for li in (o.get("lineItems", {}).get("edges", []))
                ],

                "tracking": tracking,
            })

        return {
            "found": bool(simplified),
            "orders": simplified,
            "error": None if simplified else "No matching orders found."
        }

    except Exception as exc:
        logger.error(f"GraphQL lookup error: {exc}")
        return {"found": False, "orders": [], "error": str(exc)}


def format_order_response(result: dict, customer_name: str) -> str:
    """Turn simplified Shopify order data into a human-friendly chat message."""
    if result.get("error"):
        return (
            f"I'm sorry, I ran into an issue checking your orders: {result['error']}\n\n"
            "Please contact our support team:\n"
            "📞 **Phone:** 877-968-4335\n"
            "📧 **Email:** support@genuinereplacementparts.com"
        )

    if not result.get("found") or not result.get("orders"):
        return (
            f"I couldn't find any orders associated with that name and email, {customer_name}.\n\n"
            "Please double-check your details or contact us:\n"
            "📞 **Phone:** 877-968-4335\n"
            "📧 **Email:** support@genuinereplacementparts.com"
        )

    orders = result["orders"]
    lines = [f"I found **{len(orders)}** order(s) for you, {customer_name}:\n"]

    FULFILLMENT_EMOJI = {
        "fulfilled":   "✅",
        "partial":     "🔄",
        "unfulfilled": "📦",
        "restocked":   "↩️",
    }

    for o in orders:
        fulfillment = o.get("fulfillment_status", "unfulfilled")
        emoji = FULFILLMENT_EMOJI.get(fulfillment, "📦")
        sym   = o.get("currency_symbol", "$")

        conf = f"  _(Confirmation: {o['confirmation_number']})_" if o.get("confirmation_number") else ""
        lines.append(f"{emoji} **Order {o['order_number']}** — placed {o['created_at']}{conf}")

        if o.get("cancelled_at"):
            reason = o.get("cancel_reason") or "no reason given"
            lines.append(f"   ❌ **Cancelled** ({reason.replace('_', ' ').title()})")
        else:
            payment_label     = (o.get("financial_status") or "unknown").replace("_", " ").title()
            fulfillment_label = fulfillment.replace("_", " ").title()
            total             = o.get("total_price") or "—"
            lines.append(f"   💳 Payment: **{payment_label}**  |  🚚 Fulfillment: **{fulfillment_label}**")
            lines.append(f"   💰 Total: **{sym}{total}** {o.get('currency', '')}")

        items = o.get("line_items") or []
        if items:
            lines.append("   🛒 Items:")
            for li in items:
                sku_part = f" (SKU: {li['sku']})" if li.get("sku") else ""
                lines.append(f"      • {li['quantity']}× {li['name']}{sku_part} — {sym}{li.get('price', '—')}")

        tracking = o.get("tracking") or []
        if tracking:
            lines.append("   📦 Tracking:")
            for t in tracking:
                shipment_status = (t.get("status") or "in transit").replace("_", " ").title()
                url_part = f"  🔗 {t['tracking_url']}" if t.get("tracking_url") else ""
                lines.append(f"      • {t.get('company') or 'Carrier'}: **{t['tracking_number']}** — {shipment_status}{url_part}")
        elif fulfillment != "fulfilled" and not o.get("cancelled_at"):
            lines.append("   ⏳ Your order is being prepared — tracking will be available once shipped.")

        lines.append("")  # blank line between orders

    lines.append("Is there anything else I can help you with?")
    return "\n".join(lines)

# ===========================================================================
# SHOPIFY CART
# ===========================================================================

def _shopify_graphql(query: str) -> dict:
    url = f"https://{SHOPIFY_STORE}/api/2023-10/graphql.json"
    headers = {
        "Content-Type": "application/json",
        "X-Shopify-Storefront-Access-Token": STOREFRONT_TOKEN,
    }
    res = requests.post(url, json={"query": query}, headers=headers)
    return res.json()


def _create_cart() -> str:
    result = _shopify_graphql("mutation { cartCreate { cart { id } } }")
    return result["data"]["cartCreate"]["cart"]["id"]


def _add_item_to_cart(cart_id: str, variant_id: str, quantity: int) -> dict:
    variant_gid = f"gid://shopify/ProductVariant/{variant_id}"
    query = f"""mutation {{
      cartLinesAdd(cartId: "{cart_id}", lines: [{{merchandiseId: "{variant_gid}", quantity: {quantity}}}]) {{
        cart {{ id }}
      }}
    }}"""
    return _shopify_graphql(query)