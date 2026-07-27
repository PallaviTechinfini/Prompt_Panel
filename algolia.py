"""
algolia.py — Algolia search client and all search/lookup helpers used to
query the product catalog (parts, models, availability cross-checks).
"""

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from algoliasearch.search_client import SearchClient
from config import Config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Client setup
# ---------------------------------------------------------------------------
algolia_client = SearchClient.create(Config.ALGOLIA_APP_ID, Config.ALGOLIA_API_KEY)
algolia_index = algolia_client.init_index(Config.ALGOLIA_INDEX_NAME)
index = algolia_client.init_index(Config.ALGOLIA_INDEX_NAME)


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

def _matching_webcat_filter(webcat: str) -> str | None:
    """
    Uses Algolia's facet search (search_for_facet_values) to find every exact
    named_tags.webcat value that CONTAINS the user's search term — e.g.
    searching "pump" will surface facet values like "Pump" and "Pump | Motor".
    This runs against Algolia's facet inverted index, so it's fast (typically
    single-digit ms) no matter how large the catalog is — unlike pulling a
    page of hits and scanning them in Python.

    Returns a ready-to-use `filters` string of exact-match ORs, e.g.:
        named_tags.webcat:"Pump" OR named_tags.webcat:"Pump | Motor"
    or None if no facet values matched.
    """
    try:
        facet_res = algolia_index.search_for_facet_values("named_tags.webcat", webcat)
        facet_hits = facet_res.get("facetHits", [])
    except Exception as exc:
        logger.error(f"Algolia facet search error for webcat='{webcat}': {exc}")
        return None

    if not facet_hits:
        return None

    values = [fh["value"] for fh in facet_hits if fh.get("value")]
    if not values:
        return None

    or_clause = " OR ".join(f'named_tags.webcat:"{v}"' for v in values)
    logger.info(f"webcat='{webcat}' matched facet values {values}")
    return or_clause


def search_parts_by_model_and_type(model_number: str, part_type: str) -> list[dict]:
    """
    Returns parts matching the given model number and part type (webcat).
    NOTE: Algolia's `filters` syntax only supports exact facet matches, so a
    filter like `named_tags.webcat:"pump"` will NOT match a stored value like
    "Pump | Motor". To support partial matching without sacrificing speed,
    we first ask Algolia's facet search which exact webcat values contain the
    search term (index-side, fast regardless of catalog size), then build a
    normal exact-match OR filter from those values and run the filtered
    search exactly as before.
    """
    logger.info(f"details-: model_number={model_number}, part_type={part_type}")
    webcat = part_type.strip().lower()

    webcat_filter = _matching_webcat_filter(webcat)

    # --- Attempt 1: filter entirely inside Algolia (fast path) ---
    hits = []
    if webcat_filter:
        try:
            res = algolia_index.search(model_number, {
                "filters": webcat_filter,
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
    else:
        logger.info(f"No facet values matched webcat='{webcat}' — skipping straight to fallback.")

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
        page_params = {
            "hitsPerPage": 1000,
            "attributesToRetrieve": [
                "objectID", "title", "handle", "sku", "variant_id",
                "price", "image", "images", "vendor", "product_type",
                "tags", "named_tags", "meta", "barcode", "inventory_available",
            ],
        }
        # Reuse the exact webcat filter if we found one — Algolia narrows the
        # page scan down at the index level instead of us paging through the
        # whole catalog. meta.custom.models still isn't a filterable
        # attribute, so we still need to page-scan + check it in Python.
        if webcat_filter:
            page_params["filters"] = webcat_filter
        while page < MAX_PAGES:
            res = algolia_index.search("", {**page_params, "page": page})
            page_hits = res.get("hits", [])
            if not page_hits:
                break
            logger.info(f"Fallback page {page}: fetched {len(page_hits)} hits")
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
    Returns verified keys.
    """
    verified = {}
    candidates = [
        ("part_number", detected.get("part_number")),
        ("model_number", detected.get("model_number")),
    ]
    candidates = [(field, value) for field, value in candidates if value]

    if not candidates:
        return verified

    def _lookup(field_value):
        field, value = field_value
        val_upper = str(value).strip().upper()
        logger.info(f"verify_with_algolia checking field={field}, value={value}")

        # 1. Exact SKU filter search
        try:
            res_sku = algolia_index.search("", {
                "filters": f'sku:"{value}"',
                "hitsPerPage": 5
            })
            hits_sku = res_sku.get("hits", [])
            if hits_sku:
                ptype = (hits_sku[0].get("product_type") or "").lower()
                if ptype in ["model", "part with model", "part with model nla"]:
                    return "model_number", value
                elif ptype in ["part", "nla"]:
                    return "part_number", value
        except Exception as exc:
            logger.warning(f"SKU search failed in verify_with_algolia: {exc}")

        # 2. General search for value
        res = algolia_index.search(value, {"hitsPerPage": 10})
        hits = res.get("hits", [])
        if hits:
            # Check if any hit's SKU matches value exactly
            for hit in hits:
                hit_sku = str(hit.get("sku", "")).strip().upper()
                if hit_sku == val_upper:
                    ptype = (hit.get("product_type") or "").lower()
                    if ptype in ["model", "part with model", "part with model nla"]:
                        return "model_number", value
                    elif ptype in ["part", "nla"]:
                        return "part_number", value

            # If hit was found because value appears in compatible models meta, it's a MODEL number!
            for hit in hits:
                meta = hit.get("meta") or {}
                models_raw = str(meta.get("custom", {}).get("models", "")).upper()
                if val_upper in models_raw:
                    return "model_number", value

            # Fallback to top hit product_type if available
            top_ptype = (hits[0].get("product_type") or "").lower()
            if top_ptype in ["model", "part with model", "part with model nla"]:
                return "model_number", value
            elif top_ptype in ["part", "nla"]:
                return "part_number", value

        return field, value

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
# ALGOLIA DIAGNOSTIC HELPERS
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