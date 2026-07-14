"""
OEM Appliance Assistant — main.py
Flask backend powering three intents: troubleshooting, product_search, fallback.

OPTIMIZATIONS APPLIED (no functionality changed):
  1. enrich_with_availability   → parallel Encompass calls via ThreadPoolExecutor
  2. generate_ai_product_suggestions → catalog + web-search calls run in parallel
  3. detect_intent + extract_entities_ai → merged into ONE OpenAI call per turn
  4. verify_with_algolia        → parallel part/model lookups
  5. Production WSGI hint       → use gunicorn/waitress instead of app.run(debug=True)
"""

import copy
import io
import json
import logging
import re, os
import sys
import uuid
import requests
from algoliasearch.search_client import SearchClient
from flask import Flask, jsonify, render_template, request, session, Response, stream_with_context
from flask_cors import CORS
import openai
from openai import OpenAI
from datetime import datetime, timedelta, timezone
from config import Config
import database as db
import uuid
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed


API_KEY = Config.OPENAI_API_KEY

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# ---------------------------------------------------------------------------
# App bootstrap
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.secret_key = "chatbot_secret_key"
db.init_db()   # create tables on startup if they don't exist

CORS(
    app,
    supports_credentials=True,
    origins=[
        "https://spark236.myshopify.com",
        "https://cfdb-150-129-146-122.ngrok-free.app",
    ],
)

# ---------------------------------------------------------------------------
# External clients
# ---------------------------------------------------------------------------
openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)

algolia_client = SearchClient.create(Config.ALGOLIA_APP_ID, Config.ALGOLIA_API_KEY)
algolia_index = algolia_client.init_index(Config.ALGOLIA_INDEX_NAME)
index = algolia_client.init_index(Config.ALGOLIA_INDEX_NAME)

ENCOMPASS_URL = Config.ENCOMPASS_URL
SHOPIFY_STORE = Config.SHOPIFY_STORE
STOREFRONT_TOKEN = Config.STOREFRONT_ACCESS_TOKEN
JSONUSER = os.getenv("JSONUSER") 
JSONPASSWORD = os.getenv("JSONPASSWORD")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BRAND_LIST = {
    "acer", "aeonair", "affinity", "air king", "airquest", "airtouch", "aiwa",
    "akai", "amana", "american standard", "apple", "apw wyott", "arcoaire",
    "armstrong", "asus", "audiovox", "avanti", "beko", "bosch", "bose", "braun",
    "breville", "broan", "brother", "bunn", "canon", "casio", "coleman",
    "comfortmaker", "compaq", "cuisinart", "dacor", "daewoo", "daikin", "danby",
    "dell", "delonghi", "denon", "dewalt", "electrolux", "emerson", "epson",
    "frigidaire", "fujitsu", "garmin", "ge", "google", "haier", "hamilton beach",
    "hisense", "hitachi", "hobart", "honda", "hoover", "hotpoint", "hp",
    "husqvarna", "ikea", "intel", "jbl", "jvc", "kenmore", "kitchenaid", "lg",
    "lenovo", "lexmark", "magic chef", "maytag", "microsoft", "midea",
    "mitsubishi", "napoleon", "nec", "nespresso", "nokia", "norelco", "nutone",
    "panasonic", "philips", "pioneer", "polaroid", "rca", "ricoh", "roper",
    "ryobi", "samsung", "sanyo", "sharp", "sony", "toshiba", "vizio", "whirlpool",
    "yamaha",
}

# Sentinel value sent by the frontend when the user taps "Skip"
SKIP_ANSWER = "skip"

DEFAULT_MEMORY: dict = {
    "intent": None,          # troubleshooting | product_search | order_inquiry | fallback
    "stage": "intake",       # intake | diagnose | analyze | recommend_part | refine | show_products
                             # order stages: order_ask_name | order_ask_email | order_lookup
    "diagnostic_round": 0,
    "questions_asked": [],   # tracks question text already surfaced to avoid repeats
    "answers": [],
    "entities": {
        "appliance": None,
        "brand": None,
        "model_number": None,
        "part_type": [],
        "part_number": None,
    },
    "symptoms": [],
    # ── Order-inquiry fields ──────────────────────────────────────────────────
    "order_customer_name": None,
    "order_customer_email": None,
    "order_price": None,
    # ── Context-switch handshake ──────────────────────────────────────────────
    "pending_context_switch": None,   # None | dict (see detect_context_switch)
}

# ---------------------------------------------------------------------------
# Appliance ↔ Part-type compatibility map
# ---------------------------------------------------------------------------
APPLIANCE_PART_COMPATIBILITY: dict[str, set[str]] = {
    "refrigerator": {
        "water filter", "air filter", "ice maker", "compressor", "thermostat",
        "door gasket", "gasket", "fan motor", "evaporator fan motor", "condenser fan motor",
        "water inlet valve", "door shelf", "crisper drawer", "light bulb", "defrost heater",
        "defrost thermostat", "temperature sensor", "start relay", "capacitor",
        "door hinge", "shelf bracket", "ice bin", "dispenser", "control board",
    },
    "dishwasher": {
        "drain pump", "wash pump", "spray arm", "door gasket", "gasket", "door latch",
        "control board", "water inlet valve", "heating element", "thermostat",
        "timer", "rack", "roller", "basket", "detergent dispenser", "float switch",
        "door spring", "door hinge", "tub", "circulation pump",
    },
    "washer": {
        "drain pump", "water inlet valve", "door gasket", "gasket", "belt", "motor",
        "lid switch", "door latch", "control board", "agitator", "suspension rod",
        "shock absorber", "bearing", "seal", "tub", "drum", "capacitor",
        "pressure switch", "timer", "clutch", "coupler",
    },
    "dryer": {
        "heating element", "thermal fuse", "thermostat", "belt", "drum roller",
        "idler pulley", "motor", "door gasket", "gasket", "door switch", "control board",
        "moisture sensor", "igniter", "gas valve", "drum seal", "lint filter", "vent",
    },
    "oven": {
        "heating element", "bake element", "broil element", "thermostat", "igniter",
        "door gasket", "gasket", "door hinge", "control board", "temperature sensor",
        "door spring", "oven rack", "burner cap", "burner grate", "gas valve",
    },
    "range": {
        "heating element", "bake element", "broil element", "thermostat", "igniter",
        "door gasket", "gasket", "door hinge", "control board", "temperature sensor",
        "burner cap", "burner grate", "gas valve", "drip pan", "coil element",
    },
    "microwave": {
        "magnetron", "diode", "capacitor", "door switch", "turntable motor",
        "turntable tray", "control board", "fan motor", "light bulb", "door gasket",
        "waveguide cover", "high voltage transformer",
    },
    "freezer": {
        "compressor", "thermostat", "door gasket", "gasket", "fan motor",
        "defrost heater", "defrost thermostat", "start relay", "control board",
        "door hinge", "shelf",
    },
    "ice maker": {
        "ice maker module", "water inlet valve", "ice bin", "auger motor",
        "evaporator", "thermostat", "control board", "water filter",
    },
    "air conditioner": {
        "compressor", "fan motor", "capacitor", "thermostat", "filter",
        "control board", "relay", "contactor", "evaporator coil", "condenser coil",
        "drain pan", "drain pump",
    },
}

# ---------------------------------------------------------------------------
# Session middleware
# ---------------------------------------------------------------------------
@app.before_request
def setup_session() -> None:
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    if "memory" not in session:
        session["memory"] = copy.deepcopy(DEFAULT_MEMORY)


# ---------------------------------------------------------------------------
# Routes — pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("ai_assistant/index.html")


@app.route("/compatibility-check")
def compatibility_page():
    return render_template("ai_assistant/compatibility.html")


# ===========================================================================
# ALGOLIA HELPERS
# ===========================================================================

def _algolia_search(query: str, filters: str, hits_per_page: int = 20) -> list:
    """
    Single entry-point for Algolia queries.
    Falls back to a bare keyword search when the filtered search returns nothing.
    """
    params = {
        "filters": filters,
        "hitsPerPage": hits_per_page,
        "attributesToRetrieve": [
            "objectID", "title", "handle", "sku", "variant_id",
            "price", "image", "images", "vendor", "product_type",
            "tags", "named_tags", "meta", "barcode", "inventory_available",
        ],
    }
    try:
        results = algolia_index.search(query, params)
        logger.info(f"results-:{results}")
        hits = results.get("hits", [])
        logger.info(f"hits-:{hits}")

        if not hits and (filters or query):
            logger.info("Algolia filtered search returned 0 hits — falling back to keyword search.")
            fallback_query = f"{query} {filters}".strip()
            results = algolia_index.search(fallback_query, {"hitsPerPage": hits_per_page})
            hits = results.get("hits", [])

        return hits
    except Exception as exc:
        logger.error(f"Algolia error | query='{query}' filters='{filters}' | {exc}")
        return []


def search_by_part_number(part_number: str) -> list:
    logger.info(f"inside search by part number")
    """Direct SKU lookup — part_number takes highest priority."""

    res = algolia_index.search("", {
        "filters": f"sku:{part_number}",
        "hitsPerPage": 10
    })
    logger.info(f"res-:{res}")

    hits = res.get("hits", [])
    logger.info(f"hits-:{hits}")
    if not hits:
        print(f"inside if not")
        res = algolia_index.search(part_number, {"hitsPerPage": 10})
        hits = res.get("hits", [])

    # Flag NLA products so the frontend can show "View Substitute" instead of "Add to Cart"
    for hit in hits:
        hit["is_nla"] = (hit.get("product_type") or "").lower() == "nla"

    return hits


def search_by_model_number(model_number: str) -> list:
    """Return model-page product(s) for a given model SKU."""
    return _algolia_search(
        query="",
        filters=f'sku:"{model_number}" AND product_type:"Model"',
        hits_per_page=5,
    )

def search_parts_by_model_and_type(model_number: str, part_type: str) -> list[dict]:
    """
    Returns parts matching the given model number and part type (webcat).
    OPTIMIZED: model number filter pushed into Algolia query — no more page scanning.
    Falls back to keyword search + Python filtering if the attribute isn't indexed.
    """
    logger.info(f"details-: model_number={model_number}, part_type={part_type}")
    webcat = part_type.strip().lower()

    # --- Attempt 1: filter entirely inside Algolia (fast path) ---
    try:
        res = algolia_index.search(model_number, {
            "filters": f'named_tags.webcat:"{webcat}"',
            "hitsPerPage": 50,
            "attributesToRetrieve": [
                "objectID", "title", "handle", "sku", "variant_id",
                "price", "image", "images", "vendor", "product_type",
                "tags", "named_tags", "meta", "barcode", "inventory_available",
            ],
        })
        hits = res.get("hits", [])
        logger.info(f"Fast-path Algolia search returned {len(hits)} hits for model={model_number} webcat={webcat}")
    except Exception as exc:
        logger.error(f"Algolia fast-path search error: {exc}")
        hits = []

    # --- Attempt 2: fallback — page scan with Python filtering (slow path) ---
    # Only used if fast path returns nothing, in case meta.custom.models
    # is not yet indexed as a searchable attribute in Algolia.
    if not hits:
        logger.warning(
            f"Fast-path returned 0 hits — falling back to page scan for model={model_number} webcat={webcat}. "
            f"Consider indexing meta.custom.models in Algolia to eliminate this slow path."
        )
        page = 0
        fallback_hits = []
        MAX_PAGES = 5  # Hard cap to prevent runaway scans
        while page < MAX_PAGES:
            res = algolia_index.search("", {
                "filters": f'named_tags.webcat:"{webcat}"',
                "hitsPerPage": 1000,
                "page": page,
                "attributesToRetrieve": [
                    "objectID", "title", "handle", "sku", "variant_id",
                    "price", "image", "images", "vendor", "product_type",
                    "tags", "named_tags", "meta", "barcode", "inventory_available",
                ],
            })
            page_hits = res.get("hits", [])
            if not page_hits:
                break
            logger.info(f"Fallback page {page}: fetched {len(page_hits)} hits for webcat='{webcat}'")
            for hit in page_hits:
                models_raw = str(hit.get("meta", {}).get("custom", {}).get("models", ""))
                if model_number in models_raw:
                    fallback_hits.append(hit)
            if page >= res.get("nbPages", 0) - 1:
                break
            page += 1
        hits = fallback_hits

    # --- Build result list ---
    results = []
    for hit in hits:
        meta = hit.get("meta", {})
        models_raw = str(meta.get("custom", {}).get("models", ""))
        # For fast-path hits, still verify the model number appears (Algolia keyword match may be loose)
        if hits and model_number not in models_raw and model_number.upper() not in models_raw.upper():
            continue
        results.append({
            "objectID":            hit.get("objectID"),
            "title":               hit.get("title"),
            "handle":              hit.get("handle"),
            "sku":                 hit.get("sku"),
            "variant_id":          hit.get("variant_id"),
            "price":               hit.get("price"),
            "image":               hit.get("image"),
            "images":              hit.get("images"),
            "vendor":              hit.get("vendor"),
            "product_type":        hit.get("product_type"),
            "tags":                hit.get("tags"),
            "named_tags":          hit.get("named_tags"),
            "meta":                meta,
            "barcode":             hit.get("barcode"),
            "inventory_available": hit.get("inventory_available"),
            "models_raw":          models_raw,
            "is_nla":              (hit.get("product_type") or "").lower() == "nla",
        })

    return results

def get_sample_model_numbers(appliance: str | None = None, brand: str | None = None) -> list[str]:
    """
    Fetch 3 real model SKUs from Algolia to embed in question options.
    Prevents the AI from hallucinating fake model numbers.
    """
    query = " ".join(filter(None, [brand, appliance])) or "appliance"
    try:
        results = algolia_index.search(
            query,
            {
                "filters": 'product_type:"Model"',
                "hitsPerPage": 3,
                "attributesToRetrieve": ["sku"],
            },
        )
        return [h["sku"] for h in results.get("hits", []) if h.get("sku")]
    except Exception as exc:
        logger.warning(f"get_sample_model_numbers failed: {exc}")
        return []


def verify_with_algolia(detected: dict) -> dict:
    """
    Cross-checks regex-detected part/model numbers against Algolia to avoid
    misclassification.
    OPTIMIZED: runs part_number and model_number lookups in parallel.
    Returns only verified keys.
    """
    verified = {}
    candidates = [
        ("part_number", detected.get("part_number")),
        ("model_number", detected.get("model_number")),
    ]
    # Filter out empty values
    candidates = [(field, value) for field, value in candidates if value]

    if not candidates:
        return verified

    def _lookup(field_value):
        field, value = field_value
        logger.info(f"value-{value}")
        res = algolia_index.search(value, {"hitsPerPage": 10})
        logger.info(f"res-:{res}")
        hits = res.get("hits", [])
        logger.info(f"hits-:{hits}")
        if not hits:
            return field, None
        product_type = hits[0].get("product_type", "").lower()
        logger.info(f"product_type-:{product_type}")
        if product_type in ["part", "nla"]:
            return "part_number", value
        elif product_type in ["model", "part with model", "part with model nla"]:
            return "model_number", value
        return field, None

    # OPTIMIZATION #4: run both lookups in parallel
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(_lookup, cv): cv for cv in candidates}
        for future in as_completed(futures):
            result_field, result_value = future.result()
            if result_value:
                verified[result_field] = result_value

    return verified


def normalize_part_type(value: str | list | None) -> list[str]:
    """Canonical expansion of a part_type string to Algolia webcat values."""
    if not value:
        return []
    if isinstance(value, list):
        value = value[0] if value else ""
    value = value.strip().lower()

    mapping = {
        "door gasket": ["Gasket", "Gasket | Seal"],
        "gasket": ["Gasket", "Gasket | Seal"],
        "filter": ["Water Filter", "Air Filter"],
        "ice maker": ["Ice Maker"],
        "drain pump": ["Drain Pump"],
        "water inlet valve": ["Water Inlet Valve"],
        "fan motor": ["Fan Motor"],
        "compressor": ["Compressor"],
        "thermostat": ["Thermostat"],
        "belt": ["Belt"],
    }
    return mapping.get(value, [value.title()])


# ===========================================================================
# ENCOMPASS AVAILABILITY
# ===========================================================================

def get_encompass_availability(barcode: str) -> dict:
    try:
        payload = {
            "settings": {
                "jsonUser": JSONUSER,
                "jsonPassword": JSONPASSWORD,
                "customerNumber": "27411",
                "customerPassword": "",
                "userCountryCode": "US",
                "displayCurrencyCode": "USD",
                "remoteIPAddress": "0.0.0.0",
                "serverName": "simplyparts.com",
                "programName": "JSON.WEB.ITEM.INFORMATION",
            },
            "data": {"basePN": str(barcode)},
        }
        res = requests.post(ENCOMPASS_URL, json=payload, timeout=5)
        item = res.json().get("data", {})

        returned_pn = str(item.get("basePN", ""))
        qty = int(item.get("availableQuantity", 0))
        eta_raw = (item.get("partETA") or "").strip().lower()
        eta_original = item.get("partETA")
        part_number = item.get("partNumber")

        if returned_pn and returned_pn != str(barcode):
            substitute = part_number or returned_pn
            return {
                "status": "substitute",
                "substitute_part": substitute,
                "message": f"Original part unavailable. Substitute: {substitute}",
            }

        if qty > 0:
            return {"status": "in_stock", "qty": qty, "eta": eta_original}

        if "no longer available" in eta_raw:
            return {"status": "out_of_stock"}

        if "no eta" in eta_raw or "factory backorder" in eta_raw:
            return {"status": "backorder", "eta": None}

        if eta_raw:
            return {"status": "backorder_with_eta", "eta": eta_original, "orderable": True}

        return {"status": "out_of_stock"}

    except Exception as exc:
        logger.error(f"Encompass error: {exc}")
        return {"status": "error"}


def enrich_with_availability(products: list, limit: int = 8) -> list:
    """
    OPTIMIZED: all Encompass HTTP calls run in parallel via ThreadPoolExecutor.
    Previously sequential — this saves up to 4 seconds for 8 products.
    """
    enriched = list(products)  # preserve order / avoid mutation surprises

    def _fetch_one(args):
        i, product = args
        if i >= limit:
            product["availability"] = {"status": "not_checked"}
            return
        barcode = product.get("barcode")
        if not barcode:
            product["availability"] = {"status": "no_barcode"}
            return
        availability = get_encompass_availability(barcode)
        if availability["status"] == "out_of_stock" and product.get("inventory_available"):
            availability["status"] = "limited_stock"
        product["availability"] = availability

    with ThreadPoolExecutor(max_workers=8) as executor:
        executor.map(_fetch_one, enumerate(enriched))

    return enriched


# ===========================================================================
# ENTITY & INTENT DETECTION
# ===========================================================================

def detect_intent_and_entities(message: str, memory: dict, model: str = "gpt-4o-mini") -> dict:
    """
    OPTIMIZED: Replaces the two separate calls to detect_intent() and
    extract_entities_ai() with a single combined OpenAI call.
    Saves ~0.5–1 second per turn.

    Returns a dict with keys:
        intent     : product_search | troubleshooting | order_inquiry | fallback
        appliance  : str | None
        brand      : str | None
        part_type  : str | None
        symptom    : str | None
    """
    entities = memory.get("entities", {})

    prompt = f"""You are an appliance assistant. Do TWO things at once from the user message:

1. CLASSIFY INTENT — pick exactly one:
   - "product_search"  → user wants to find/buy a specific part (mentions part name, part number, model number, brand, or wants a replacement)
   - "troubleshooting" → user has a problem/symptom and needs diagnosis
   - "order_inquiry"   → user asks about existing order, tracking, shipment, return, refund
   - "fallback"        → greeting, off-topic, or cannot be classified above

2. EXTRACT ENTITIES from the message (concise, lowercase, null if not mentioned):
   - appliance  : type of appliance (e.g. "refrigerator", "washer", "dryer")
   - brand      : appliance brand (e.g. "ge", "lg", "whirlpool") — null if not mentioned
   - part_type  : specific part name (e.g. "drain pump", "water filter", "door gasket") — null if not mentioned
   - symptom    : described problem (e.g. "not cooling", "leaking") — null if not mentioned

Current known context:
- Appliance: {entities.get('appliance') or 'unknown'}
- Brand: {entities.get('brand') or 'unknown'}
- Model number: {entities.get('model_number') or 'unknown'}
- Part type: {entities.get('part_type') or 'unknown'}

Intent rules:
1. Brand name mentioned (e.g. "Samsung", "GE", "LG", "Whirlpool") → ALWAYS "product_search", never "fallback"
2. Appliance type mentioned (e.g. "refrigerator", "washer") → ALWAYS "product_search", never "fallback"
3. Part name / part number / model number mentioned → "product_search"
4. Symptom / malfunction described → "troubleshooting"
5. Both part and symptom → "troubleshooting" takes priority
6. Order status / tracking / return / refund → "order_inquiry"
7. "fallback" ONLY for messages with zero appliance context — e.g. pure greetings ("hi", "hello") or completely unrelated topics ("how do I make pasta")
8. NEVER return "fallback" if ANY of these are present: brand, appliance type, part name, part number, model number, or symptom

User message: "{message}"

Return ONLY valid JSON, no markdown:
{{"intent": "...", "appliance": null, "brand": null, "part_type": null, "symptom": null}}"""

    try:
        res = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        result = json.loads(res.choices[0].message.content)

        # Validate intent
        valid_intents = {"product_search", "troubleshooting", "order_inquiry", "fallback"}
        if result.get("intent") not in valid_intents:
            logger.warning(f"Combined AI returned unexpected intent '{result.get('intent')}', defaulting to fallback")
            result["intent"] = "fallback"

        logger.info(f"Combined intent+entities: {result}")
        return result

    except Exception as exc:
        logger.error(f"detect_intent_and_entities failed: {exc}")
        # Keyword fallback for intent
        msg = message.lower()
        intent = "fallback"
        if any(k in msg for k in ["part", "motor", "belt", "filter", "compressor", "element", "pump", "valve", "thermostat"]):
            intent = "product_search"
        return {"intent": intent, "appliance": None, "brand": None, "part_type": None, "symptom": None}


# Keep individual functions as thin wrappers so nothing else in the codebase breaks
def detect_intent(message: str, memory: dict, model: str = "gpt-4o-mini") -> str:
    """Thin wrapper — calls the combined function and returns only the intent."""
    return detect_intent_and_entities(message, memory, model=model).get("intent", "fallback")


def extract_entities_ai(user_message: str, model: str = "gpt-4o-mini") -> dict:
    """
    Kept for backward-compatibility but in the main chat() route we now call
    detect_intent_and_entities() once instead of this + detect_intent() separately.
    """
    prompt = f"""Extract appliance information from the user message. Return JSON only.

RULES:
- Keep values concise and lowercase.
- If a field is not mentioned, return null.

FIELDS:
- appliance: type of appliance (e.g. "refrigerator", "washer", "dryer", "dishwasher")
- brand: appliance brand if mentioned (e.g. "ge", "lg", "whirlpool"). Return null if none.
- part_type: specific part name (e.g. "drain pump", "water filter", "door gasket")
- symptom: described problem (e.g. "not cooling", "leaking", "making noise")

USER: "{user_message}"

OUTPUT (JSON only, no markdown):
{{"appliance": null, "brand": null, "part_type": null, "symptom": null}}"""

    try:
        res = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        return json.loads(res.choices[0].message.content)
    except Exception as exc:
        logger.error(f"extract_entities_ai failed: {exc}")
        return {}


def validate_brand(message: str) -> str | None:
    """
    Whole-word brand match against BRAND_LIST.

    NOTE: previously this used a plain substring check (`brand in msg`), which
    caused false positives like matching brand "ge" inside the word
    "refrigerator" (...refri-GE-rator...), or "lg" inside other words. That
    made the assistant silently default/override the brand to "ge" on almost
    any refrigerator message. Word-boundary regex matching fixes this.

    Brands are checked longest-first so multi-word brands (e.g. "american
    standard") take priority over any shorter brand that might otherwise
    match a substring of them.
    """
    msg = message.lower()
    for brand in sorted(BRAND_LIST, key=len, reverse=True):
        if re.search(r"\b" + re.escape(brand) + r"\b", msg):
            return brand
    return None


def detect_alphanumeric_codes(user_message: str) -> dict:
    """
    Regex-based detection of potential part/model codes.
    Returns raw detections to be verified by Algolia.
    """
    words = re.findall(r"\b[A-Za-z0-9\-\/]{5,}\b", user_message)
    detected: dict = {"model_number": None, "part_number": None}

    for word in words:
        has_digits = any(c.isdigit() for c in word)
        has_alpha = any(c.isalpha() for c in word)
        if has_digits and has_alpha:
            detected["model_number"] = word
        elif word.isdigit() and len(word) >= 6:
            detected["part_number"] = word

    return detected


def merge_entities(memory: dict, new_data: dict, source: str = "ai") -> dict:
    """
    source:
        - "verified" → trusted (Algolia)
        - "ai"       → unverified extraction

    Writing rules per field:
        symptom    – always appended (never overwritten)
        part_type  – accumulated (AI-safe)
        appliance  – written freely by AI; update if a new value arrives
        brand      – written freely by AI; update if a new value arrives
        model_number / part_number – verified source only
    """

    for key, value in new_data.items():
        if not value:
            continue

        if key == "symptom":
            if value not in memory["symptoms"]:
                memory["symptoms"].append(value)

        elif key == "part_type":
            incoming = [value] if isinstance(value, str) else value
            existing = set(memory["entities"].get("part_type") or [])
            existing.update(incoming)
            memory["entities"]["part_type"] = list(existing)

        elif key == "appliance":
            memory["entities"]["appliance"] = value

        elif key == "brand":
            if source == "ai":
                # Allow update if brand is not yet set, OR if the new value differs
                # (user explicitly switched brand — don't silently keep the old one)
                existing_brand = memory["entities"].get("brand")
                if not existing_brand or existing_brand.lower() != value.lower():
                    memory["entities"]["brand"] = value
            else:
                memory["entities"]["brand"] = value

        else:
            if source != "verified":
                continue
            if key in memory["entities"] and not memory["entities"].get(key):
                memory["entities"][key] = value

    return memory


# ===========================================================================
# CONTEXT SWITCH DETECTION
# ===========================================================================

def check_part_appliance_compatibility(appliance: str | None, part_types: list[str]) -> list[str]:
    if not appliance or not part_types:
        return []

    appliance_key = appliance.strip().lower()
    valid_parts = APPLIANCE_PART_COMPATIBILITY.get(appliance_key)

    if valid_parts is None:
        return []

    incompatible = []
    for pt in part_types:
        pt_lower = pt.strip().lower()
        is_compatible = any(
            pt_lower in valid.lower() or valid.lower() in pt_lower
            for valid in valid_parts
        )
        if not is_compatible:
            incompatible.append(pt)

    return incompatible


def detect_context_switch(memory: dict, new_entities: dict, user_message: str) -> dict | None:
    old_entities = memory.get("entities", {})
    has_prior_context = bool(
        old_entities.get("appliance") or old_entities.get("brand") or
        old_entities.get("model_number") or old_entities.get("part_type")
    )

    if not has_prior_context:
        return None

    changes: dict = {}
    switch_type: str | None = None
    incompatible_parts: list[str] = []

    old_appliance = (old_entities.get("appliance") or "").strip().lower()
    new_appliance = (new_entities.get("appliance") or "").strip().lower()
    if new_appliance and old_appliance and new_appliance != old_appliance:
        changes["appliance"] = (old_appliance, new_appliance)
        switch_type = "appliance_change"

    old_brand = (old_entities.get("brand") or "").strip().lower()
    new_brand = (new_entities.get("brand") or "").strip().lower()
    if new_brand and old_brand and new_brand != old_brand:
        changes["brand"] = (old_brand, new_brand)
        switch_type = "full_switch" if switch_type == "appliance_change" else "brand_change"

    effective_appliance = new_appliance or old_appliance
    new_parts = new_entities.get("part_type")
    if new_parts:
        if isinstance(new_parts, str):
            new_parts = [new_parts]
        incompatible_parts = check_part_appliance_compatibility(effective_appliance, new_parts)

    if incompatible_parts and not switch_type:
        switch_type = "part_incompatible"

    if not switch_type and not incompatible_parts:
        return None

    old_ctx_parts = []
    if old_brand:
        old_ctx_parts.append(old_brand.title())
    if old_appliance:
        old_ctx_parts.append(old_appliance)
    old_ctx = " ".join(old_ctx_parts) or "your current appliance"

    new_ctx_parts = []
    if changes.get("brand"):
        new_ctx_parts.append(changes["brand"][1].title())
    if changes.get("appliance"):
        new_ctx_parts.append(changes["appliance"][1])
    new_ctx = " ".join(new_ctx_parts)

    if switch_type == "part_incompatible":
        part_list = ", ".join(incompatible_parts)
        effective_appliance_display = effective_appliance or "this appliance"
        message = (
            f"Heads up — a **{part_list}** is not typically found on a **{effective_appliance_display}**. "
            f"Would you like to continue searching for a {part_list} anyway, "
            f"or were you thinking of a different appliance?"
        )
    elif switch_type == "appliance_change":
        message = (
            f"It looks like you've switched from a **{old_ctx}** to a **{new_ctx}**. "
            f"Would you like to start a new search for the {new_ctx}, "
            f"or continue where we left off with the {old_ctx}?"
        )
    elif switch_type == "brand_change":
        message = (
            f"I noticed the brand changed from **{changes['brand'][0].title()}** "
            f"to **{changes['brand'][1].title()}**. "
            f"Would you like to start fresh for the {new_ctx or changes['brand'][1].title()}, "
            f"or keep the current context?"
        )
    else:  # full_switch
        message = (
            f"It looks like you've switched from a **{old_ctx}** to a **{new_ctx}**. "
            f"Would you like to start a new search for the {new_ctx}, "
            f"or continue with the current context?"
        )

    return {
        "type": switch_type,
        "changed_fields": changes,
        "incompatible_parts": incompatible_parts,
        "new_entities": new_entities,
        "message": message,
        "suggested_action": "continue_or_switch",
    }


def apply_context_switch(memory: dict, switch_info: dict) -> dict:
    new_entities = switch_info.get("new_entities", {})
    changed_fields = switch_info.get("changed_fields", {})

    if "appliance" in changed_fields:
        memory["entities"] = copy.deepcopy(DEFAULT_MEMORY["entities"])
        memory["stage"] = "intake"
        memory["intent"] = None
        memory["diagnostic_round"] = 0
        memory["questions_asked"] = []
        memory["answers"] = []
        memory["symptoms"] = []

    elif "brand" in changed_fields:
        memory["entities"]["brand"] = None
        memory["entities"]["model_number"] = None
        memory["entities"]["part_number"] = None
        memory["stage"] = "intake"

    memory = merge_entities(memory, new_entities, source="ai")

    new_brand = new_entities.get("brand")
    if new_brand and new_brand in BRAND_LIST:
        memory["entities"]["brand"] = new_brand

    return memory


# ===========================================================================
# AI FLOW FUNCTIONS
# ===========================================================================

def _call_openai(
    prompt: str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.2,
    *,
    session_id: str | None = None,
    message_id: int | None = None,
    call_type: str = "generic",
) -> dict:
    """Shared OpenAI call with JSON parsing, error resilience, and DB logging."""
    try:
        res = openai_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        text = res.choices[0].message.content
        clean = re.sub(r"```(?:json)?|```", "", text).strip()
        parsed = json.loads(clean)

        tokens_in  = res.usage.prompt_tokens if res.usage else 0
        tokens_out = res.usage.completion_tokens if res.usage else 0

        if session_id:
            try:
                db.save_ai_call(
                    session_id=session_id,
                    message_id=message_id,
                    call_type=call_type,
                    model=model,
                    prompt=prompt,
                    response=text,
                    tokens_input=tokens_in,
                    tokens_output=tokens_out,
                )
            except Exception as db_exc:
                logger.warning(f"DB save_ai_call failed: {db_exc}")

        return parsed

    except json.JSONDecodeError as exc:
        logger.error(f"OpenAI JSON parse error ({model}): {exc}")
        return {}
    except Exception as exc:
        logger.error(f"OpenAI call failed ({model}): {exc}")
        return {}


def troubleshoot_ai(memory: dict, user_message: str, sample_models: list[str], *, session_id: str | None = None, message_id: int | None = None, model: str = "gpt-4o") -> dict:
    """
    Diagnostic engine for troubleshooting intent.
    """
    appliance_known = bool((memory.get("entities") or {}).get("appliance"))
    model_options_suffix = ["Where to find my model number?", "Other"] if appliance_known else ["Other"]
    sample_model_str = json.dumps(
        sample_models + model_options_suffix
        if sample_models
        else model_options_suffix
    )

    already_asked = memory.get("questions_asked", [])
    diagnostic_round = memory.get("diagnostic_round", 0)

    prompt = f"""You are a senior appliance diagnostic engineer.

SESSION MEMORY:
{json.dumps(memory, indent=2)}

USER MESSAGE:
"{user_message}"

STAGE RULES:
- diagnostic_round = {diagnostic_round}
- questions_asked so far = {json.dumps(already_asked)}

IF diagnostic_round == 0 (first contact):
  Ask EXACTLY 3 questions (Q1, Q2, Q3). No more, no less.

IF diagnostic_round >= 1 AND model_number AND part_type are both known:
  Set stage = "recommend_part". Return empty questions [].
  The backend will fetch products automatically.

IF diagnostic_round >= 1 but still missing model_number or part_type:
  Ask only the missing question(s). Max 2 questions.

QUESTION STRUCTURE:
Q1 — Identification: ask for brand OR model_number.
  - If asking for model_number, options MUST be: {sample_model_str}
  - If asking for brand, list 4–5 real appliance brands + "Other".

Q2 — Symptom detail: a specific question about the issue behavior.
  - 4–5 options describing possible behaviors + "Other".

Q3 — Secondary diagnostic: environment/condition/sound/duration.
  - 4–5 options + "Other".

PART DETECTION:
Before generating questions, infer likely faulty parts from the symptom:
  - not cooling → compressor, thermostat, evaporator fan motor
  - not draining → drain pump, drain hose blockage
  - not filling → water inlet valve, pressure switch
  - not spinning → motor, belt, lid switch, capacitor
  - leaking → door gasket, drain hose, pump seal
  - not heating → heating element, thermal fuse, igniter
  - noise → fan motor, bearing, belt, compressor

RULES:
- NEVER repeat a question that is already in questions_asked.
- NEVER use placeholder model numbers like "ABC123" or "MODEL1".
- EVERY question MUST include "Other" as the second-to-last option and "Skip" as the VERY LAST option.
- DO NOT recommend products — that happens after this stage.
- If fault is clear enough, set stage = "recommend_part" and stop asking.

OUTPUT (JSON only, no markdown):
{{
  "stage": "diagnose | analyze | recommend_part",
  "response": "Short empathetic acknowledgment + what you're about to ask",
  "questions": [
    {{"question": "...", "options": ["...", "...", "...", "...", "Other"]}}
  ],
  "likely_parts": ["part1", "part2"],
  "causes": ["cause1", "cause2"],
  "entities": {{"appliance": null, "brand": null, "model_number": null, "part_type": null}}
}}"""

    result = _call_openai(prompt, model="gpt-4o", temperature=0.2, session_id=session_id, message_id=message_id, call_type="troubleshoot")

    if not result:
        return {
            "stage": "diagnose",
            "response": "I'm having trouble processing that. Could you describe the issue again?",
            "questions": [],
            "likely_parts": [],
            "causes": [],
            "entities": {},
        }

    return result


def product_search_ai(memory: dict, user_message: str, sample_models: list[str], *, session_id: str | None = None, message_id: int | None = None, model: str = "gpt-4o-mini") -> dict:
    """
    Guides the user through product_search intent.
    """
    entities = memory["entities"]
    appliance_known = bool(entities.get("appliance"))
    model_options_suffix = ["Where to find my model number?", "Other"] if appliance_known else ["Other"]
    sample_model_str = json.dumps(
        sample_models + model_options_suffix
        if sample_models
        else model_options_suffix
    )

    prompt = f"""You are an OEM appliance parts assistant.

SESSION MEMORY:
{json.dumps(memory, indent=2)}

USER MESSAGE:
"{user_message}"

PRIORITY RULES (check in order):
1. If part_number is known → set stage = "show_products", no questions.
2. If model_number AND part_type are both known → set stage = "show_products", no questions.
3. If model_number is known but part_type is missing → ask for part_type only.
   - Provide real part type options relevant to the appliance (if known).
   - Always include "Other" as last option.
4. If part_type is known but model_number is missing → ask for model_number only.
   - Options MUST be: {sample_model_str}
5. If only brand or appliance is known → ask one focused follow-up question.
   - Ask for model_number first if appliance is known.

QUESTION RULES:
- Ask only for MISSING information. Never re-ask what's already in memory.
- Each question MUST have 3–5 options + "Other" second-to-last + "Skip" always last.
- When asking for model_number, use this exact options format: {sample_model_str}
- NEVER ask about symptoms, issues, or problems.
- NEVER use placeholder options like "Option 1" or "ABC123".

OUTPUT (JSON only, no markdown):
{{
  "stage": "refine | show_products",
  "response": "Helpful short message to the user",
  "suggestions": [
    {{"question": "...", "options": ["...", "...", "...", "Other"]}}
  ],
  "entities": {{"appliance": null, "brand": null, "model_number": null, "part_type": null, "part_number": null}}
}}"""

    result = _call_openai(prompt, model=model, temperature=0.1, session_id=session_id, message_id=message_id, call_type="product_search")

    if not result:
        return {
            "stage": "refine",
            "response": "Could you tell me more about the part you need?",
            "suggestions": [],
            "entities": {},
        }

    return result


# ===========================================================================
# AI PRODUCT SUGGESTIONS
# ===========================================================================

def generate_ai_product_suggestions(entities: dict, products: list, *, session_id: str | None = None, message_id: int | None = None, selected_model: str = "gpt-4o") -> list:
    """
    Always returns two sections of suggestions:
      1. Catalog picks  — top 3 ranked from Algolia results (when available)
      2. AI suggestions — 2-3 web-search-based alternatives (always, regardless of catalog)

    OPTIMIZED: both catalog ranking call and web-search call now run in parallel
    via ThreadPoolExecutor. Previously sequential — this saves 5-8 seconds.
    """
    logger.info(f"inside generate_ai_product_suggestions | products_count={len(products)}")

    appliance  = entities.get("appliance") or "appliance"
    brand      = entities.get("brand") or "unknown"
    model_num  = entities.get("model_number") or "unknown"
    part_type  = entities.get("part_type") or "unknown"
    if isinstance(part_type, list):
        part_type = ", ".join(part_type)

    combined: list = []

    # ------------------------------------------------------------------
    # Helper: catalog ranking call (Part 1)
    # ------------------------------------------------------------------
    def _run_catalog_suggestions():
        if not products:
            return []
        compact = [
            {
                "index": i,
                "title": p.get("title", ""),
                "sku": p.get("sku", ""),
                "price": p.get("price", ""),
                "vendor": p.get("vendor", ""),
                "webcat": (p.get("named_tags") or {}).get("webcat", ""),
            }
            for i, p in enumerate(products[:20])
        ]

        catalog_prompt = f"""You are an OEM appliance parts expert.

The customer needs:
- Appliance: {appliance}
- Brand: {brand}
- Model: {model_num}
- Part type: {part_type}

Available products:
{json.dumps(compact, indent=2)}

Pick the TOP 3 most relevant products for this customer.
Return ONLY valid JSON array, no markdown:
[
  {{
    "index": 0,
    "name": "Short display name",
    "part_number": "SKU here",
    "short_reason": "One sentence why this is the best match",
    "source": "catalog"
  }}
]"""

        # Use cheaper model for catalog ranking when possible
        selected_model_catalog = selected_model if selected_model != "gpt-4o" else "gpt-4o-mini"
        try:
            res = openai_client.chat.completions.create(
                model=selected_model_catalog,
                messages=[{"role": "user", "content": catalog_prompt}],
                temperature=0,
            )
            raw = res.choices[0].message.content.strip()
            raw = raw.replace("```json", "").replace("```", "").strip()
            catalog_suggestions = json.loads(raw)

            if session_id:
                try:
                    db.save_ai_call(
                        session_id=session_id, message_id=message_id,
                        call_type="ai_suggestions", model=selected_model_catalog,
                        prompt=catalog_prompt, response=res.choices[0].message.content,
                        tokens_input=res.usage.prompt_tokens if res.usage else 0,
                        tokens_output=res.usage.completion_tokens if res.usage else 0,
                    )
                except Exception as db_exc:
                    logger.warning(f"DB save_ai_call (catalog suggestions) failed: {db_exc}")

            return catalog_suggestions
        except Exception as e:
            logger.error(f"AI product suggestions (catalog) error: {e}")
            return []

    # ------------------------------------------------------------------
    # Helper: web-search suggestions call (Part 2)
    # ------------------------------------------------------------------
    def _run_web_search_suggestions():
        logger.info(f"Fetching AI web-search suggestions (always-on, web_search_preview).")

        WEB_SEARCH_MODEL = "gpt-4o"

        system_instruction = (
            "You are a strict OEM appliance parts lookup agent with web search access. "
            "Your ONLY job is to return part numbers that you have PERSONALLY VERIFIED exist on a retailer webpage during THIS session. "
            "\n\n"
            "ABSOLUTE RULES — violating any of these makes your response worthless:\n"
            "1. NEVER return a part number you have not seen on a live webpage in this session.\n"
            "2. NEVER return a part number just because it 'sounds right' or you recall it from training data.\n"
            "3. Before including any part, you must have opened or read a specific retailer URL that lists that exact part number AND confirms it fits the exact model number provided.\n"
            "4. If you search and find no verified results, return an empty array: []\n"
            "5. Return ONLY a valid JSON array. No markdown. No explanation. No apology text."
        )

        ai_prompt =f"""Your task: Find real, in-stock OEM replacement parts for the appliance below by searching the web.

APPLIANCE DETAILS:
- Type        : {appliance}
- Brand       : {brand}
- Model Number: {model_num}
- Part Needed : {part_type}

════════════════════════════════════════
MANDATORY SEARCH SEQUENCE — run ALL steps:
════════════════════════════════════════

STEP 1 — Direct model search:
  Search: "{model_num} {part_type} OEM"
  → Open at least 2 result pages and extract exact part numbers listed as compatible with {model_num}.

STEP 2 — Retailer-specific search:
  Search: "{model_num} {part_type} partselect.com"
  Search: "{model_num} {part_type} repairclinic.com"
  → Open result pages. Only extract part numbers explicitly listed under model {model_num}.

STEP 3 — Parent brand check (only if applicable):
  Sub-brand mappings: Maytag/Amana/JennAir → Whirlpool | Frigidaire/Tappan → Electrolux | Dacor → Samsung | Thermador/Bosch → BSH
  If {brand} is a sub-brand, also search: "<parent_brand> {model_num} {part_type} OEM"

STEP 4 — Deduplication:
  If the same part number appears on multiple retailer sites, include it ONLY ONCE.
  Choose the vendor with the most complete product page (best compatibility info).

════════════════════════════════════════
VERIFICATION CHECKLIST (for each part before including it):
════════════════════════════════════════
  ✅ I opened a real URL that contains this exact part number
  ✅ That page explicitly lists model {model_num} as compatible (or lists a range that includes it)
  ✅ The part number on the page matches character-for-character what I'm returning
  ✅ This part number has NOT already been included in my results

If ANY checkbox fails → DO NOT include that part.

════════════════════════════════════════
OUTPUT FORMAT — return ONLY this JSON array:
════════════════════════════════════════
[
  {{
    "name": "<exact part name as shown on retailer page>",
    "part_number": "<exact part number, character-for-character from retailer page>",
    "vendor": "<retailer name: PartSelect | RepairClinic | AppliancePartsPros | Encompass | etc.>",
    "model_confirmed": true,                                                                                                                                                                                
    "short_reason": "<one sentence citing the specific retailer page that lists {model_num} as compatible>",
    "search_url": "<direct URL of the product page where you found and verified this part>"
  }}
]

REMINDER: If you cannot find any part that passes ALL verification checks, return: []
Do NOT return parts to fill a quota. An empty array is the correct answer if nothing is verified."""

        try:
            res = openai_client.responses.create(
                model=WEB_SEARCH_MODEL,
                tools=[{"type": "web_search_preview"}],
                input=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user",   "content": ai_prompt},
                ],
                temperature=0.1,
                max_output_tokens=2048,
            )

            raw = ""
            for block in res.output:
                if block.type == "message":
                    for content in block.content:
                        if content.type == "output_text":
                            raw = content.text.strip()
                            break

            logger.info(f"AI web-search suggestions raw response: {raw}")

            if not raw:
                logger.warning("AI web-search suggestions returned empty response.")
                return []

            raw = raw.replace("```json", "").replace("```", "").strip()
            ai_suggestions = json.loads(raw)

            if session_id:
                try:
                    db.save_ai_call(
                        session_id=session_id, message_id=message_id,
                        call_type="ai_suggestions_web", model=WEB_SEARCH_MODEL,
                        prompt=ai_prompt, response=raw,
                        tokens_input=0, tokens_output=0,
                    )
                except Exception as db_exc:
                    logger.warning(f"DB save_ai_call (web suggestions) failed: {db_exc}")

            return ai_suggestions
        except Exception as e:
            logger.error(f"AI web-search suggestions error: {e}")
            return []

    # ------------------------------------------------------------------
    # OPTIMIZATION #2: Run both calls in parallel
    # ------------------------------------------------------------------
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_catalog    = executor.submit(_run_catalog_suggestions)
        future_web_search = executor.submit(_run_web_search_suggestions)
        catalog_suggestions = future_catalog.result()
        ai_web_suggestions  = future_web_search.result()

    # Merge catalog results
    for s in catalog_suggestions:
        idx = s.get("index")
        if idx is not None and idx < len(products):
            combined.append({**s, "full_product": products[idx]})

    # Merge web-search results
    for s in ai_web_suggestions:
        combined.append({
            "name":         s.get("name", ""),
            "part_number":  s.get("part_number"),
            "vendor":       s.get("vendor", ""),
            "short_reason": s.get("short_reason", ""),
            "search_url":   s.get("search_url", ""),
            "source":       "ai_suggestion",
            "full_product": None,
        })

    return combined


# ===========================================================================
# PRODUCT SEARCH EXECUTION
# ===========================================================================

def execute_product_search(entities: dict, *, session_id: str | None = None, message_id: int | None = None, selected_model: str = "gpt-4o") -> tuple[list, str, list]:
    """
    Executes the correct Algolia query based on available entities.
    Returns (products_list, response_message, ai_suggestions).
    Priority: part_number > model+part_type > model_only > general
    """
    part_number = entities.get("part_number")
    model_number = entities.get("model_number")
    part_types = entities.get("part_type") or []
    if isinstance(part_types, str):
        part_types = [part_types]

    # 1. Part number — highest priority
    if part_number:
        products = search_by_part_number(part_number)
        products = enrich_with_availability(products)
        ai_suggestions = generate_ai_product_suggestions(entities, products, session_id=session_id, message_id=message_id, selected_model=selected_model)
        return products, f"Here are the results for part number **{part_number}**.", ai_suggestions

    # 2. Model + part type
    if model_number and part_types:
        logger.info(f"inside model number and part type search")
        all_products: list = []
        for pt in part_types:
            hits = search_parts_by_model_and_type(model_number, pt)
            all_products.extend(hits)

        # Deduplicate by objectID; strip non-Part products
        seen: set = set()
        unique_products: list = []
        for p in all_products:
            if (p.get("product_type") or "").lower() != "part":
                logger.debug(
                    f"execute_product_search: skipping non-Part product "
                    f"objectID={p.get('objectID')} type={p.get('product_type')}"
                )
                continue
            pid = p.get("objectID") or p.get("id") or str(p)
            if pid not in seen:
                seen.add(pid)
                unique_products.append(p)

        unique_products = enrich_with_availability(unique_products)
        ai_suggestions = generate_ai_product_suggestions(entities, unique_products, session_id=session_id, message_id=message_id, selected_model=selected_model)
        parts_label = ", ".join(part_types)
        return (
            unique_products,
            f"Here are compatible **{parts_label}** parts for model **{model_number}**.",
            ai_suggestions,
        )

    # 3. Model only
    if model_number:
        products = search_by_model_number(model_number)
        return products, f"Here is information for model **{model_number}**.", []

    return [], "I need a bit more information to find the right parts.", []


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
# MAIN CHAT ROUTE
# ===========================================================================

@app.route("/chat", methods=["POST"])
def chat():
    user_message: str = (request.json or {}).get("message", "").strip()
    selected_model: str = (request.json or {}).get("model", "gpt-4o").strip() or "gpt-4o"
    if not user_message:
        return jsonify({"error": "Empty message."}), 400

    # -----------------------------------------------------------------------
    # 0. Grab (or create) session ID and ensure a DB row exists
    # -----------------------------------------------------------------------
    session_id: str = session.get("session_id") or str(uuid.uuid4())
    session["session_id"] = session_id
    try:
        db.ensure_session(session_id)
    except Exception as _db_exc:
        logger.warning(f"DB ensure_session failed: {_db_exc}")

    # -----------------------------------------------------------------------
    # 1. Load session memory
    # -----------------------------------------------------------------------
    memory: dict = session.get("memory") or copy.deepcopy(DEFAULT_MEMORY)

    # -----------------------------------------------------------------------
    # Helper: persist a completed turn to DB
    # -----------------------------------------------------------------------
    def _save_turn(ai_response_text: str, intent: str, products: list, ai_suggestions: list, suggestions: list | None = None) -> int:
        """Save message + products. Returns message_id (0 on failure)."""
        combined_products = []
        for p in (products or []):
            combined_products.append({
                "source":       "algolia",
                "product_id":   p.get("objectID") or p.get("id"),
                "title":        p.get("title"),
                "sku":          p.get("sku"),
                "price":        str(p.get("price", "")),
                "vendor":       p.get("vendor"),
                "image":        p.get("image"),
                "availability": p.get("availability") or {},
                "variant_id":   p.get("variant_id"),
                "handle":       p.get("handle"),
                "product_type": p.get("product_type"),
                "is_nla":       p.get("is_nla", False),
            })
        for s in (ai_suggestions or []):
            full = s.get("full_product") or {}
            combined_products.append({
                "source":       s.get("source", "ai_suggestion"),
                "product_id":   s.get("part_number") or full.get("objectID"),
                "title":        s.get("name") or full.get("title"),
                "sku":          s.get("part_number") or full.get("sku"),
                "price":        str(full.get("price", "")),
                "vendor":       s.get("vendor") or full.get("vendor"),
                "image":        full.get("image"),
                "availability": full.get("availability") or {},
                "variant_id":   full.get("variant_id"),
                "handle":       full.get("handle"),
                "short_reason": s.get("short_reason"),
                "search_url":   s.get("search_url"),
            })
        try:
            msg_id = db.save_message(
                session_id=session_id,
                user_message=user_message,
                ai_message=ai_response_text,
                intent=intent,
                stage=memory.get("stage", ""),
                entities=memory.get("entities", {}),
                suggestions=suggestions or [],
                products=combined_products,
            )
            db.save_products(
                session_id=session_id,
                message_id=msg_id,
                algolia_products=products,
                ai_suggestions=ai_suggestions,
            )
            return msg_id
        except Exception as db_exc:
            logger.warning(f"DB save_turn failed: {db_exc}")
            return 0

    # -----------------------------------------------------------------------
    # 2. Determine if we are mid order-inquiry flow.
    # -----------------------------------------------------------------------
    order_in_progress = (
        memory.get("intent") == "order_inquiry"
        and memory.get("stage") in ("order_ask_email", "order_ask_price")
    )

    # -----------------------------------------------------------------------
    # 2b. Handle pending context-switch handshake FIRST.
    # -----------------------------------------------------------------------
    pending_switch = memory.get("pending_context_switch")
    if pending_switch and not order_in_progress:
        msg_lower = user_message.lower().strip()

        switch_keywords = {
            "yes", "switch", "new", "new search", "start over", "reset",
            "change", "different", "start fresh", "new appliance",
        }
        _pending_new = pending_switch.get("new_entities") or {}
        if _pending_new.get("appliance"):
            switch_keywords.add(_pending_new["appliance"].lower())
        if _pending_new.get("brand"):
            switch_keywords.add(_pending_new["brand"].lower())

        continue_keywords = {
            "no", "continue", "keep", "same", "ignore", "stay", "current",
            "keep going", "never mind", "nevermind", "nope",
        }

        wants_switch = any(k in msg_lower for k in switch_keywords)
        wants_continue = any(k in msg_lower for k in continue_keywords)

        if not wants_switch and not wants_continue:
            new_appliance = (pending_switch.get("new_entities") or {}).get("appliance", "")
            new_brand = (pending_switch.get("new_entities") or {}).get("brand", "")
            if new_appliance and new_appliance in msg_lower:
                wants_switch = True
            elif new_brand and new_brand in msg_lower:
                wants_switch = True
            else:
                wants_continue = True

        if wants_switch:
            memory = apply_context_switch(memory, pending_switch)
            memory["pending_context_switch"] = None
            session["memory"] = memory

            new_entities = pending_switch.get("new_entities", {})
            new_appliance = new_entities.get("appliance", "")
            new_brand = new_entities.get("brand", "")
            new_ctx = " ".join(filter(None, [
                new_brand.title() if new_brand else "",
                new_appliance,
            ])) or "new appliance"

            confirmation_text = (
                f"Got it! I've started a fresh search for your **{new_ctx}**. "
                f"What part or issue can I help you with?"
            )
            _save_turn(confirmation_text, memory.get("intent") or "product_search", [], [], suggestions=[])
            return jsonify({
                "response": confirmation_text,
                "intent": memory.get("intent") or "product_search",
                "stage": memory.get("stage", "intake"),
                "context_switch_applied": True,
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": memory["entities"],
            })

        else:  # wants_continue
            memory["pending_context_switch"] = None
            session["memory"] = memory
            continue_text = (
                "No problem! Let's continue with your current appliance. "
                "How can I help you further?"
            )
            _save_turn(continue_text, memory.get("intent") or "product_search", [], [], suggestions=[])
            return jsonify({
                "response": continue_text,
                "intent": memory.get("intent") or "product_search",
                "stage": memory.get("stage", "intake"),
                "context_switch_applied": False,
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": memory["entities"],
            })

    # -----------------------------------------------------------------------
    # 3. Detect alphanumeric codes + verify against Algolia
    # -----------------------------------------------------------------------
    if not order_in_progress:
        raw_detected = detect_alphanumeric_codes(user_message)
        verified = verify_with_algolia(raw_detected)
        logger.info(f"Detected: {raw_detected} | Verified: {verified}")

        for key in ["part_number", "model_number"]:
            if verified.get(key):
                logger.info(f"inside if")
                memory["entities"][key] = verified[key]
    else:
        logger.info("Detected: skipped (order flow) | Verified: skipped")

    # -----------------------------------------------------------------------
    # 3b. sample_models placeholder — computed after entity merge in step 4.
    #     For the is_skip path (no step 4), entities are already in memory
    #     from prior turns, so we compute it here using what's available.
    # -----------------------------------------------------------------------
    is_skip = user_message.strip().lower() == SKIP_ANSWER and not order_in_progress

    if is_skip:
        logger.info("User tapped Skip — bypassing entity extraction and intent re-detection.")
        # Entities from prior turns are already populated in memory here
        sample_models = get_sample_model_numbers(
            appliance=memory["entities"].get("appliance"),
            brand=memory["entities"].get("brand"),
        )
        logger.info(f"sample_models (skip path): {sample_models}")
        memory["diagnostic_round"] = max(memory.get("diagnostic_round", 0), 1)
        session["memory"] = memory

        current_intent = memory.get("intent") or "troubleshooting"
        skip_text = "No problem — skipping that one. Let me continue."

        if current_intent == "troubleshooting":
            ai_result = troubleshoot_ai(memory, "", sample_models, session_id=session_id, model=selected_model)
            memory = merge_entities(memory, ai_result.get("entities") or {})
            if ai_result.get("stage"):
                memory["stage"] = ai_result["stage"]
            for q in ai_result.get("questions") or []:
                q_text = q.get("question", "")
                if q_text and q_text not in memory["questions_asked"]:
                    memory["questions_asked"].append(q_text)
            session["memory"] = memory
            _save_turn(skip_text, current_intent, [], [], suggestions=ai_result.get("questions") or [])
            return jsonify({
                "response": skip_text,
                "intent": current_intent,
                "stage": memory["stage"],
                "skipped": True,
                "suggestions": ai_result.get("questions") or [],
                "products": [],
                "ai_suggestions": [],
                "entities": memory["entities"],
                "causes": ai_result.get("causes") or [],
                "likely_parts": ai_result.get("likely_parts") or [],
            })

        else:  # product_search
            ai_result = product_search_ai(memory, "", sample_models, session_id=session_id, model=selected_model)
            memory = merge_entities(memory, ai_result.get("entities") or {})
            if ai_result.get("stage"):
                memory["stage"] = ai_result["stage"]
            entities = memory["entities"]
            if bool(entities.get("part_number")) or (bool(entities.get("model_number")) and bool(entities.get("part_type"))):
                products, response_text, ai_suggestions = execute_product_search(entities, session_id=session_id, selected_model=selected_model)
                memory["stage"] = "show_products"
                session["memory"] = memory
                _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
                return jsonify({
                    "response": response_text,
                    "intent": "product_search",
                    "stage": "show_products",
                    "skipped": True,
                    "suggestions": [],
                    "products": products,
                    "ai_suggestions": ai_suggestions,
                    "entities": entities,
                })
            session["memory"] = memory
            _save_turn(skip_text, current_intent, [], [], suggestions=ai_result.get("suggestions") or [])
            return jsonify({
                "response": skip_text,
                "intent": current_intent,
                "stage": memory["stage"],
                "skipped": True,
                "suggestions": ai_result.get("suggestions") or [],
                "products": [],
                "ai_suggestions": [],
                "entities": entities,
            })

    # -----------------------------------------------------------------------
    # 4. OPTIMIZED: Intent detection + entity extraction in ONE AI call
    #    Previously two separate OpenAI calls — now merged into one.
    # -----------------------------------------------------------------------
    if order_in_progress:
        logger.info("Skipping intent+entity detection — order_inquiry flow in progress.")
        new_intent = memory["intent"]
        extracted = {}
    else:
        combined_result = detect_intent_and_entities(user_message, memory, model=selected_model)
        new_intent = combined_result.get("intent", "fallback")
        extracted = {
            "appliance": combined_result.get("appliance"),
            "brand":     combined_result.get("brand"),
            "part_type": combined_result.get("part_type"),
            "symptom":   combined_result.get("symptom"),
        }

        # Don't downgrade a known intent to fallback on follow-up messages
        if new_intent == "fallback" and memory["intent"] in ("product_search", "troubleshooting", "order_inquiry"):
            logger.info(f"Intent kept as '{memory['intent']}' (AI returned fallback on follow-up)")
        else:
            memory["intent"] = new_intent

        # If AI returned fallback but still extracted an entity, upgrade intent.
        # Handles cases where the model extracts brand/appliance/part but misclassifies intent.
        if memory["intent"] == "fallback":
            ai_extracted_entity = any([
                combined_result.get("appliance"),
                combined_result.get("brand"),
                combined_result.get("part_type"),
                combined_result.get("symptom"),
            ])
            if ai_extracted_entity:
                upgraded = "troubleshooting" if combined_result.get("symptom") else "product_search"
                memory["intent"] = upgraded
                logger.info(f"Intent upgraded fallback → {upgraded} (AI extracted entities despite fallback)")

        # validate_brand() is authoritative — overrides the AI brand extraction
        brand = validate_brand(user_message)
        if brand:
            extracted["brand"] = brand
            # Brand detected means the user is talking about an appliance —
            # never leave the intent as fallback in this case.
            if memory["intent"] == "fallback":
                memory["intent"] = "product_search"
                logger.info(f"Intent upgraded from fallback → product_search (validate_brand found: {brand})")

        # -------------------------------------------------------------------
        # 4b. Context-switch detection
        # -------------------------------------------------------------------
        if not memory.get("pending_context_switch"):
            switch_info = detect_context_switch(memory, extracted, user_message)
            if switch_info:
                logger.info(f"Context switch detected: {switch_info['type']} | {switch_info['changed_fields']}")
                memory["pending_context_switch"] = switch_info
                session["memory"] = memory

                switch_message = switch_info["message"]
                _save_turn(switch_message, memory.get("intent") or "product_search", [], [], suggestions=[
                    {"question": switch_message, "options": ["Yes, start fresh", "No, keep current context"]}
                ])
                return jsonify({
                    "response": switch_message,
                    "intent": memory.get("intent") or "product_search",
                    "stage": memory.get("stage", "intake"),
                    "context_switch_pending": True,
                    "context_switch_type": switch_info["type"],
                    "suggestions": [
                        {
                            "question": switch_message,
                            "options": ["Yes, start fresh", "No, keep current context"],
                        }
                    ],
                    "products": [],
                    "ai_suggestions": [],
                    "entities": memory["entities"],
                })

        memory = merge_entities(memory, extracted)

        # validate_brand() is a direct regex match against BRAND_LIST — always
        # authoritative. Force-write it here so merge_entities' "don't overwrite"
        # guard can never silently keep a stale brand when the user says a new one.
        if brand:
            memory["entities"]["brand"] = brand
            logger.info(f"validate_brand force-applied: {brand}")

    # -----------------------------------------------------------------------
    # 4c. Compute sample_models now that entities are fully populated
    # -----------------------------------------------------------------------
    sample_models = get_sample_model_numbers(
        appliance=memory["entities"].get("appliance"),
        brand=memory["entities"].get("brand"),
    )
    logger.info(f"sample_models (main path): {sample_models}")

    logger.info(f"Memory after merge: {memory}")

    # -----------------------------------------------------------------------
    # 5. Post-merge intent override
    # -----------------------------------------------------------------------
    entities = memory["entities"]
    if entities.get("model_number") and entities.get("part_type"):
        if memory["intent"] != "product_search":
            logger.info("Intent overridden → product_search (model + part_type both known)")
            memory["intent"] = "product_search"

    # -----------------------------------------------------------------------
    # 6. Route by intent
    # -----------------------------------------------------------------------
    intent = memory["intent"]
    entities = memory["entities"]
    products: list = []

    # ===== FALLBACK =====
    if intent == "fallback":
        # ----------------------------------------------------------------
        # If the user mentioned a brand (or any partial entity like appliance
        # or part_type), don't dead-end them — pivot to product_search and
        # ask follow-up questions to gather the missing details.
        # ----------------------------------------------------------------
        # Check both persisted memory AND what was extracted this turn,
        # because merge_entities has not yet run when we reach this block.
        has_partial_entity = bool(
            entities.get("brand")        or extracted.get("brand")
            or entities.get("appliance") or extracted.get("appliance")
            or entities.get("part_type") or extracted.get("part_type")
            or entities.get("model_number")
            or entities.get("part_number")
        )

        if has_partial_entity:
            logger.info(
                "Fallback with partial entities detected — pivoting to product_search "
                f"(brand={entities.get('brand')}, appliance={entities.get('appliance')}, "
                f"part_type={entities.get('part_type')})"
            )
            memory["intent"] = "product_search"
            memory["stage"] = "refine"
            session["memory"] = memory

            # Delegate to product_search_ai to generate the right follow-up question(s)
            ai_result = product_search_ai(
                memory, user_message, sample_models,
                session_id=session_id, message_id=None, model=selected_model,
            )
            memory = merge_entities(memory, ai_result.get("entities") or {})
            if ai_result.get("stage"):
                memory["stage"] = ai_result["stage"]
            session["memory"] = memory

            response_text = ai_result.get("response") or (
                f"Sure, I can help you find the right part! "
                f"Could you tell me a bit more about what you need?"
            )
            suggestions = ai_result.get("suggestions") or []

            _save_turn(response_text, "product_search", [], [], suggestions=suggestions)
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": memory["stage"],
                "suggestions": suggestions,
                "products": [],
                "ai_suggestions": [],
                "entities": memory["entities"],
            })

        # No entity context at all — genuine fallback
        fallback_text = (
            "I'm here to help with appliance troubleshooting and finding OEM parts. "
            "For anything else, please contact our support team:\n\n"
            "**Phone:** 877968-4335\n"
            "**Email:** support@yourstore.com\n"
            "**Live Chat:** Available on our website 9am–6pm EST"
        )
        session["memory"] = memory
        _save_turn(fallback_text, "fallback", [], [], suggestions=[])
        return jsonify({
            "response": fallback_text,
            "intent": "fallback",
            "suggestions": [],
            "products": [],
            "ai_suggestions": [],
            "entities": entities,
        })

    # ===== TROUBLESHOOTING =====
    if intent == "troubleshooting":
        ai_result = troubleshoot_ai(memory, user_message, sample_models, session_id=session_id, model=selected_model)
        logger.info(f"Troubleshoot AI result: {ai_result}")

        memory = merge_entities(memory, ai_result.get("entities") or {})

        likely_parts = ai_result.get("likely_parts") or []
        if likely_parts:
            existing = set(memory["entities"].get("part_type") or [])
            existing.update(likely_parts)
            memory["entities"]["part_type"] = list(existing)

        for q in ai_result.get("questions") or []:
            q_text = q.get("question", "")
            if q_text and q_text not in memory["questions_asked"]:
                memory["questions_asked"].append(q_text)

        if user_message.lower() not in ["", "other"] and memory["diagnostic_round"] == 0:
            pass
        elif memory.get("stage") in ("diagnose", "analyze"):
            memory["diagnostic_round"] += 1

        if ai_result.get("stage"):
            memory["stage"] = ai_result["stage"]

        model_number = entities.get("model_number")
        part_types = memory["entities"].get("part_type") or []
        if isinstance(part_types, str):
            part_types = [part_types]

        if model_number and part_types and memory["stage"] in ("recommend_part", "analyze"):
            logger.info("Switching intent → product_search (have model + part_type).")
            memory["intent"] = "product_search"
            memory["stage"] = "show_products"
            products, response_text, ai_suggestions = execute_product_search(memory["entities"], session_id=session_id, selected_model=selected_model)
            session["memory"] = memory
            _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": "show_products",
                "suggestions": [],
                "products": products,
                "ai_suggestions": ai_suggestions,
                "entities": memory["entities"],
            })

        session["memory"] = memory
        resp_text = ai_result.get("response", "")
        _save_turn(resp_text, "troubleshooting", [], [], suggestions=ai_result.get("questions") or [])
        return jsonify({
            "response": resp_text,
            "intent": "troubleshooting",
            "stage": memory["stage"],
            "suggestions": ai_result.get("questions") or [],
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"],
            "causes": ai_result.get("causes") or [],
            "likely_parts": likely_parts,
        })

    # ===== PRODUCT SEARCH =====
    if intent == "product_search":

        has_part_number = bool(entities.get("part_number"))
        has_model_and_part = bool(entities.get("model_number")) and bool(entities.get("part_type"))

        if has_part_number or has_model_and_part:
            products, response_text, ai_suggestions = execute_product_search(entities, session_id=session_id, selected_model=selected_model)
            memory["stage"] = "show_products"
            session["memory"] = memory
            _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": "show_products",
                "suggestions": [],
                "products": products,
                "ai_suggestions": ai_suggestions,
                "entities": entities,
            })

        ai_result = product_search_ai(memory, user_message, sample_models, session_id=session_id, model=selected_model)
        logger.info(f"Product search AI result: {ai_result}")

        memory = merge_entities(memory, ai_result.get("entities") or {})
        if ai_result.get("stage"):
            memory["stage"] = ai_result["stage"]

        entities = memory["entities"]
        has_part_number = bool(entities.get("part_number"))
        has_model_and_part = bool(entities.get("model_number")) and bool(entities.get("part_type"))

        if has_part_number or has_model_and_part:
            products, response_text, ai_suggestions = execute_product_search(entities, session_id=session_id, selected_model=selected_model)
            memory["stage"] = "show_products"
            session["memory"] = memory
            _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": "show_products",
                "suggestions": [],
                "products": products,
                "ai_suggestions": ai_suggestions,
                "entities": entities,
            })

        session["memory"] = memory
        resp_text = ai_result.get("response", "")
        _save_turn(resp_text, "product_search", [], [], suggestions=ai_result.get("suggestions") or [])
        return jsonify({
            "response": resp_text,
            "intent": "product_search",
            "stage": memory["stage"],
            "suggestions": ai_result.get("suggestions") or [],
            "products": [],
            "ai_suggestions": [],
            "entities": entities,
        })

    # ===== ORDER INQUIRY =====
    if intent == "order_inquiry":
        order_stage = memory.get("stage", "intake")

        # Stage 1: first entry — ask for email
        if order_stage not in ("order_ask_email", "order_ask_price", "order_lookup"):
            memory["stage"] = "order_ask_email"
            response_text = (
                "I'd be happy to help you check your order status! 🛒\n\n"
                "To look up your order securely, I'll need to verify a couple of details.\n\n"
                "**What is the email address used when placing the order?**"
            )
            session["memory"] = memory
            _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "order_inquiry",
                "stage": "order_ask_email",
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": entities,
            })

        # Stage 2: capture email & ask for order price for confirmation
        if order_stage == "order_ask_email":
            email_candidate = user_message.strip()
            if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email_candidate):
                response_text = (
                    "That doesn't look like a valid email address. "
                    "Could you please re-enter the **email address** used when placing your order?"
                )
                session["memory"] = memory
                _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
                return jsonify({
                    "response": response_text,
                    "intent": "order_inquiry",
                    "stage": "order_ask_email",
                    "suggestions": [],
                    "products": [],
                    "ai_suggestions": [],
                    "entities": entities,
                })

            memory["order_customer_email"] = email_candidate
            memory["stage"] = "order_ask_price"
            response_text = (
                f"Thanks! 👍\n\n"
                "For security, could you please confirm the **total price of your order** "
                "(e.g. $45.99)?"
            )
            session["memory"] = memory
            _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "order_inquiry",
                "stage": "order_ask_price",
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": entities,
            })

        # Stage 3: capture price, verify, then query Shopify
        if order_stage == "order_ask_price":
            price_input = user_message.strip()
            logger.info(f"Price input: {price_input}")

            price_match = re.search(r"[\d]+(?:[.,]\d+)?", price_input.replace(",", "."))
            if not price_match:
                response_text = (
                    "I couldn't read that as a price. "
                    "Please enter the **order total** (e.g. 45.99 or $45.99)."
                )
                session["memory"] = memory
                _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
                return jsonify({
                    "response": response_text,
                    "intent": "order_inquiry",
                    "stage": "order_ask_price",
                    "suggestions": [],
                    "products": [],
                    "ai_suggestions": [],
                    "entities": entities,
                })

            memory["order_price"] = price_match.group(0)
            memory["stage"] = "order_lookup"
            session["memory"] = memory

            logger.info(
                f"Looking up Shopify orders for email='{memory['order_customer_email']}' "
                f"price_confirmation='{memory['order_price']}'"
            )
            shopify_result = lookup_shopify_orders_graphql(
                customer_email=memory["order_customer_email"],
            )

            if shopify_result.get("found") and shopify_result.get("orders"):
                entered_price = float(memory["order_price"])
                matched_orders = [
                    o for o in shopify_result["orders"]
                    if abs(float(o.get("total_price") or 0) - entered_price) < 1.0
                ]
                if not matched_orders:
                    response_text = (
                        "⚠️ The order price you entered doesn't match what we have on file.\n\n"
                        "Please double-check the total and try again, or contact our support team:\n"
                        "📞 **Phone:** 877-968-4335\n"
                        "📧 **Email:** support@genuinereplacementparts.com"
                    )
                    memory["stage"] = "order_ask_price"
                    session["memory"] = memory
                    _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
                    return jsonify({
                        "response": response_text,
                        "intent": "order_inquiry",
                        "stage": "order_ask_price",
                        "suggestions": [],
                        "products": [],
                        "ai_suggestions": [],
                        "entities": entities,
                    })
                shopify_result["orders"] = matched_orders

            display_name = memory["order_customer_email"]
            response_text = format_order_response(shopify_result, display_name)

            session["memory"] = memory
            _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "order_inquiry",
                "stage": "order_lookup",
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": entities,
                "order_data": shopify_result.get("orders", []),
            })

        # Already completed lookup — handle follow-up questions
        lower_msg = user_message.lower()
        if any(kw in lower_msg for kw in ["another", "different order", "check again", "new order"]):
            memory["order_customer_name"]  = None
            memory["order_customer_email"] = None
            memory["order_price"]          = None
            memory["stage"] = "order_ask_email"
            response_text = "Sure! Let's look up a different order.\n\n**What is the email address used for that order?**"
            session["memory"] = memory
            _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "order_inquiry",
                "stage": "order_ask_email",
                "suggestions": [],
                "products": [],
                "ai_suggestions": [],
                "entities": entities,
            })

        response_text = (
            "I've already pulled up the order details above. "
            "If you need further assistance, please contact us:\n\n"
            "📞 **Phone:** 877-968-4335\n"
            "📧 **Email:** support@genuinereplacementparts.com"
        )
        session["memory"] = memory
        _save_turn(response_text, "order_inquiry", [], [], suggestions=[])
        return jsonify({
            "response": response_text,
            "intent": "order_inquiry",
            "stage": "order_lookup",
            "suggestions": [],
            "products": [],
            "ai_suggestions": [],
            "entities": entities,
        })

    # Should never reach here
    return jsonify({"error": "Unknown intent."}), 500


# ===========================================================================
# ALGOLIA DIAGNOSTIC ROUTE
# ===========================================================================

def _parse_models_from_meta(meta: dict, part_sku: str = "") -> list[str]:
    """Extract and parse model numbers from Algolia product meta."""
    custom = meta.get("custom") or {}
    models_raw = custom.get("models", "")
    if not models_raw:
        return []
    try:
        if isinstance(models_raw, list):
            raw_json = models_raw[0]
        else:
            raw_json = models_raw
        doc = json.loads(raw_json)
        parsed = []
        def _walk(node):
            if node.get("type") == "text":
                parsed.extend([s.strip() for s in node.get("value", "").split(",") if s.strip()])
            for c in node.get("children", []):
                _walk(c)
        _walk(doc)
        return parsed
    except Exception:
        if isinstance(models_raw, str):
            return [s.strip() for s in models_raw.split(",") if s.strip()]
        return []


@app.route("/debug/algolia-inspect", methods=["GET"])
def algolia_inspect():
    query        = request.args.get("query", "thermostat").strip()
    sku          = request.args.get("sku", "").strip()
    product_type = request.args.get("product_type", "").strip()
    limit        = min(int(request.args.get("limit", 10)), 50)

    TAG = "[algolia_inspect]"

    if sku:
        logger.info(f"{TAG} Single SKU lookup: sku='{sku}'")
        try:
            results = algolia_index.search(
                "",
                {
                    "filters": f'sku:"{sku}"',
                    "hitsPerPage": 1,
                    "attributesToRetrieve": [
                        "objectID", "sku", "title", "product_type",
                        "tags", "named_tags", "meta",
                    ],
                },
            )
            hits = results.get("hits", [])
        except Exception as exc:
            logger.error(f"{TAG} Algolia error on SKU lookup: {exc}")
            return jsonify({"error": str(exc)}), 500

        if not hits:
            return jsonify({"sku": sku, "found": False})

        hit = hits[0]
        meta = hit.get("meta") or {}
        custom = meta.get("custom") or {}

        parsed_models = _parse_models_from_meta(meta, part_sku=sku)
        parsed_parts  = []
        try:
            parts_raw = custom.get("parts", [])
            if parts_raw:
                raw_json = parts_raw[0] if isinstance(parts_raw, list) else parts_raw
                doc = json.loads(raw_json)
                def _walk_parts(node):
                    if node.get("type") == "text":
                        parsed_parts.extend([s.strip() for s in node.get("value","").split(",") if s.strip()])
                    for c in node.get("children", []):
                        _walk_parts(c)
                _walk_parts(doc)
        except Exception:
            pass

        result = {
            "found": True,
            "objectID":     hit.get("objectID"),
            "sku":          hit.get("sku"),
            "title":        hit.get("title"),
            "product_type": hit.get("product_type"),
            "tags":         hit.get("tags"),
            "named_tags":   hit.get("named_tags"),
            "meta_custom_keys": list(custom.keys()),
            "meta_custom_models_raw":  custom.get("models"),
            "meta_custom_parts_raw":   custom.get("parts"),
            "parsed_compatible_models": parsed_models[:30],
            "parsed_compatible_parts":  parsed_parts[:30],
        }

        logger.info(f"{TAG} SKU='{sku}' product_type='{hit.get('product_type')}' "
                    f"named_tags={hit.get('named_tags')} "
                    f"parsed_models_count={len(parsed_models)} "
                    f"parsed_parts_count={len(parsed_parts)}")
        return jsonify(result)

    filters = f'product_type:"{product_type}"' if product_type else ""
    logger.info(f"{TAG} Keyword search: query='{query}' filters='{filters}' limit={limit}")

    try:
        results = algolia_index.search(
            query,
            {
                "filters": filters,
                "hitsPerPage": limit,
                "attributesToRetrieve": [
                    "objectID", "sku", "title", "product_type",
                    "tags", "named_tags",
                ],
            },
        )
        hits = results.get("hits", [])
    except Exception as exc:
        logger.error(f"{TAG} Algolia error: {exc}")
        return jsonify({"error": str(exc)}), 500

    logger.info(f"{TAG} Returned {len(hits)} hit(s) for query='{query}'")

    webcat_values_seen: dict[str, int] = {}
    product_types_seen: dict[str, int] = {}
    summary = []

    for h in hits:
        pt  = h.get("product_type", "MISSING")
        nt  = h.get("named_tags") or {}
        wc  = nt.get("webcat", "MISSING")

        product_types_seen[pt]  = product_types_seen.get(pt, 0) + 1
        if isinstance(wc, list):
            for w in wc:
                webcat_values_seen[w] = webcat_values_seen.get(w, 0) + 1
        else:
            webcat_values_seen[wc] = webcat_values_seen.get(wc, 0) + 1

        summary.append({
            "sku":          h.get("sku"),
            "title":        h.get("title"),
            "product_type": pt,
            "named_tags":   nt,
        })

        logger.info(
            f"{TAG} hit sku={h.get('sku')!r:25s} product_type={pt!r:20s} "
            f"named_tags.webcat={wc!r}"
        )

    return jsonify({
        "query":               query,
        "filters_applied":     filters,
        "total_hits":          len(hits),
        "product_types_seen":  product_types_seen,
        "webcat_values_seen":  webcat_values_seen,
        "hits_summary":        summary,
    })


# ===========================================================================
# COMPATIBILITY CHECK
# ===========================================================================

@app.route("/check-compatibility", methods=["POST"])
def check_compatibility():
    data = request.json or {}
    p_num = str(data.get("part_number", "")).strip().upper()
    m_num = str(data.get("model_number", "")).strip().upper()
    p_brand = str(data.get("part_brand", "Unknown")).strip()
    m_brand = str(data.get("model_brand", "Unknown")).strip()

    if not p_num or not m_num:
        return jsonify({"error": "part_number and model_number are required"}), 400

    # prompt = f"""You are an expert appliance parts compatibility specialist.

    # YOUR TASK:
    # Determine if part number {p_num} (Brand: {p_brand}) is compatible with appliance model {m_num} (Brand: {m_brand}).

    # IMPORTANT INSTRUCTIONS:
    # - Use web search to find real compatibility data before giving a verdict
    # - Search for:
    #     1. "{p_num} {m_num} compatible"
    #     2. "{p_num} compatible models"
    #     3. "{p_brand} {m_brand} OEM relationship parent company"
    #     4. site:encompass.com OR site:partselect.com OR site:repairclinic.com {p_num} {m_num}
    # - Cross-brand OEM is very common in appliances (e.g. Samsung owns Dacor, Whirlpool owns Maytag/KitchenAid/Amana, Electrolux owns Frigidaire, BSH owns Bosch/Thermador/Gaggenau)
    # - Never assume incompatibility just because part brand differs from model brand — always verify via search first

    # After searching, return ONLY valid JSON, no markdown:
    # {{
    # "compatible": "YES or NO or POSSIBLY",
    # "confidence_score": <0-100>,
    # }}"""

    prompt = f"""
Check compatibility between part {p_num} (brand {p_brand}) and model {m_num} (brand {m_brand}).

Rules:
- Use web search before deciding
- Verify OEM/cross-brand relationships (many brands are linked)
- Do NOT assume incompatibility from different brands

Search:
"{p_num} {m_num} compatible"
"{p_num} compatible models"
"{p_brand} {m_brand} OEM parent"
site:encompass.com OR site:partselect.com OR site:repairclinic.com {p_num} {m_num}

Return ONLY JSON:
{{
  "compatible": "YES|NO|POSSIBLY",
}}
"""

    try:
        res = openai_client.responses.create(
            model="gpt-4o",
            tools=[{"type": "web_search_preview"}],
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are an appliance parts compatibility expert with web search access. "
                             "Always search before giving a verdict. Never assume incompatibility "
                        "based on brand name alone — verify corporate relationships via search. "
                        "Return only valid JSON in your final response, no markdown."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_output_tokens=2048,
        )

        input_tokens  = res.usage.input_tokens
        logger.info(f"input tokens-:,{input_tokens}")
        output_tokens = res.usage.output_tokens
        logger.info(f"output tokens-:{output_tokens}")
        logger.info(f"Total tokens:{res.usage.total_tokens}")


        raw = ""
        for block in res.output:
            if block.type == "message":
                for content in block.content:
                    if content.type == "output_text":
                        raw = content.text.strip()
                        break

        if not raw:
            return jsonify({"error": "Empty response from model"}), 500

        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        result = json.loads(raw)

        return jsonify({
            "compatible": result.get("compatible", "NO"),

        })

    except json.JSONDecodeError as exc:
        logger.error(f"JSON parse error: {exc} | Raw: {raw}")
        return jsonify({"error": "Failed to parse response", "raw": raw}), 500
    except Exception as exc:
        logger.error(f"Compatibility check error: {exc}")
        return jsonify({"error": str(exc)}), 500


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


@app.route("/add-to-cart", methods=["POST"])
def add_to_cart():
    data = request.json or {}
    variant_id = data.get("variant_id")
    quantity = int(data.get("quantity", 1))

    if not variant_id:
        return jsonify({"error": "Missing variant_id"}), 400

    try:
        cart_id = session.get("cart_id") or _create_cart()
        session["cart_id"] = cart_id
        _add_item_to_cart(cart_id, variant_id, quantity)
        return jsonify({"success": True, "cart_id": cart_id})
    except Exception as exc:
        logger.error(f"Add to cart error: {exc}")
        return jsonify({"error": str(exc)}), 500


@app.route("/track-event", methods=["POST"])
def track_event():
    data = request.json
    session_id: str = session.get("session_id")
    logger.info(f"session-;{session_id}")

    db.save_product_event(
        session_id = session_id,
        message_id = data.get("message_id"),
        product_id = data.get("product_id"),
        event_type = data.get("event_type"),
    )

    return {"status": "ok"}


# ===========================================================================
# SESSION RESET
# ===========================================================================

@app.route("/reset-session", methods=["POST"])
def reset_session():
    session.clear()
    session["session_id"] = str(uuid.uuid4())
    session["memory"] = copy.deepcopy(DEFAULT_MEMORY)
    session.modified = True
    logger.info(f"Session reset: {session['session_id']}")
    return jsonify({"ok": True, "memory": session["memory"]})


# ===========================================================================
# ANALYTICS PAGE + API
# ===========================================================================

@app.route("/analytics")
def analytics_page():
    return render_template("ai_assistant/analytics.html")


@app.route("/api/analytics/overview", methods=["GET"])
def analytics_overview():
    range_ = request.args.get("range", "daily")
    if range_ not in ("daily", "weekly", "monthly"):
        range_ = "daily"
    try:
        data = db.get_overview(range_)
        return jsonify(data)
    except Exception as exc:
        logger.error(f"Analytics overview error: {exc}")
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/analytics/ai-calls", methods=["GET"])
def analytics_ai_calls():
    session_id = request.args.get("session_id", "").strip()

    if not session_id:
        return jsonify({"calls": {}, "error": "Missing session_id"}), 400

    try:
        calls = db.get_ai_calls_for_session(session_id)
        return jsonify({"calls": calls})
    except Exception as exc:
        logger.error(f"Analytics ai-calls error: {exc}")
        return jsonify({"calls": {}, "error": str(exc)}), 500


@app.route("/api/analytics/chats", methods=["GET"])
def analytics_chats():
    range_ = request.args.get("range", "daily")
    bucket = request.args.get("bucket", "")
    if range_ not in ("daily", "weekly", "monthly"):
        range_ = "daily"
    try:
        sessions = db.get_sessions_for_bucket(range_, bucket)
        return jsonify({"sessions": sessions})
    except Exception as exc:
        logger.error(f"Analytics chats error: {exc}")
        return jsonify({"sessions": [], "error": str(exc)}), 500


@app.route("/api/analytics/cart-events", methods=["GET"])
def analytics_cart_events():
    range_ = request.args.get("range", "daily")
    if range_ not in ("daily", "weekly", "monthly"):
        range_ = "daily"
    try:
        data = db.get_cart_events(range_)
        return jsonify(data)
    except Exception as exc:
        logger.error(f"Analytics cart-events error: {exc}")
        return jsonify({"status": "error", "message": str(exc)}), 500


if __name__ == "__main__":
    # -------------------------------------------------------------------------
    # For development only. In production use gunicorn or waitress:
    #
    #   gunicorn -w 4 --threads 2 -b 0.0.0.0:5000 main:app
    #
    # or on Windows:
    #   pip install waitress
    #   waitress-serve --port=5000 main:app
    # -------------------------------------------------------------------------
    app.run(debug=True)