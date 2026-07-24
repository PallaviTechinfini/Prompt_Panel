"""
entities.py — Session memory defaults, brand/appliance constants, and entity
extraction / merging / context-switch logic for the OEM Appliance Assistant.
"""

import re
import copy
import logging

logger = logging.getLogger(__name__)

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
    "qa_history": [],        # tracks list of {"question": str, "answer": str} pairs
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
# Appliance <-> Part-type compatibility map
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
# Brand validation / alphanumeric code detection
# ---------------------------------------------------------------------------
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


def detect_appliance_mention(message: str) -> str | None:
    """
    Whole-word appliance match against the known appliance keys
    (APPLIANCE_PART_COMPATIBILITY). Mirrors validate_brand(): cheap, local,
    no AI call. Used to decide — BEFORE any short-circuit to Algolia — whether
    the current message introduces appliance context that didn't exist before.

    Checked longest-first so multi-word appliances (e.g. "air conditioner",
    "ice maker") take priority over any shorter appliance name that might
    otherwise match a substring of them.
    """
    msg = message.lower()
    for appliance in sorted(APPLIANCE_PART_COMPATIBILITY.keys(), key=len, reverse=True):
        if re.search(r"\b" + re.escape(appliance) + r"\b", msg):
            return appliance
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

# ---------------------------------------------------------------------------
# Context switch detection
# ---------------------------------------------------------------------------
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


def filter_parts_by_appliance(appliance: str | None, parts: list[str]) -> list[str]:
    """Return only parts that are compatible with the appliance."""
    if not appliance or not parts:
        return parts or []

    appliance_key = appliance.strip().lower()
    valid_parts = APPLIANCE_PART_COMPATIBILITY.get(appliance_key)
    if valid_parts is None:
        return parts

    compatible = []
    for pt in parts:
        pt_lower = pt.strip().lower()
        is_compatible = any(
            pt_lower in valid.lower() or valid.lower() in pt_lower
            for valid in valid_parts
        )
        if is_compatible:
            compatible.append(pt)
        else:
            logger.warning(f"Filtered out incompatible part '{pt}' for appliance '{appliance}'")
    return compatible


def detect_context_switch(memory: dict, new_entities: dict, user_message: str) -> dict | None:
    old_entities = memory.get("entities", {})
    has_prior_context = bool(
        old_entities.get("appliance") or old_entities.get("brand") or
        old_entities.get("model_number") or old_entities.get("part_type") or
        old_entities.get("part_number")
    )

    if not has_prior_context:
        return None

    changes: dict = {}
    switch_type: str | None = None
    incompatible_parts: list[str] = []

    # A stale part_number/model_number is "prior context" too — if the user
    # never told us an appliance/brand but we're already locked onto a
    # specific part, and they now mention one for the first time, that part
    # may not even belong to the new appliance/brand. Treat it the same as
    # an explicit change rather than silently keeping the old part attached.
    has_locked_part = bool(old_entities.get("part_number") or old_entities.get("model_number"))

    old_appliance = (old_entities.get("appliance") or "").strip().lower()
    new_appliance = (new_entities.get("appliance") or "").strip().lower()
    if new_appliance and new_appliance != old_appliance and (old_appliance or has_locked_part):
        changes["appliance"] = (old_appliance, new_appliance)
        switch_type = "appliance_change"

    old_brand = (old_entities.get("brand") or "").strip().lower()
    new_brand = (new_entities.get("brand") or "").strip().lower()
    if new_brand and new_brand != old_brand and (old_brand or has_locked_part):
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
    old_part_ref = old_entities.get("part_number") or old_entities.get("model_number")
    if old_ctx_parts:
        old_ctx = " ".join(old_ctx_parts)
    elif old_part_ref:
        old_ctx = f"part {old_part_ref}"
    else:
        old_ctx = "your current appliance"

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