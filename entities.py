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
UNIVERSAL_PARTS: set[str] = {
    "power cord", "cord", "power cable", "power wire", "plug", "electric cord",
    "wire harness", "harness", "wire", "wiring", "wire connector",
    "fuse", "thermal fuse", "inline fuse",
    "screw", "bolt", "nut", "washer", "clip", "clamp", "bracket", "mount", "mounting bracket",
    "knob", "dial", "button", "switch",
    "relay", "overload", "capacitor", "timer", "control board", "board", "main board", "display board", "module", "circuit board",
    "sensor", "thermistor", "temperature sensor", "probe",
    "terminal", "terminal block",
    "foot", "leg", "leveling leg", "levelling leg", "glide",
    "handle", "door handle",
    "seal", "gasket", "door gasket",
    "light bulb", "bulb", "lamp", "light",
    "touch up paint", "paint",
    "manual", "user manual",
    "filter",
    "hose", "drain hose", "fill hose", "pipe", "tube", "tubing",
}

# ---------------------------------------------------------------------------
# Appliance <-> Part-type compatibility map
# ---------------------------------------------------------------------------
APPLIANCE_PART_COMPATIBILITY: dict[str, set[str]] = {
    "refrigerator": {
        "water filter", "air filter", "ice maker", "compressor", "thermostat",
        "door gasket", "gasket", "fan motor", "evaporator fan motor", "condenser fan motor",
        "water inlet valve", "door shelf", "shelf", "crisper drawer", "drawer", "light bulb", "defrost heater",
        "defrost thermostat", "temperature sensor", "start relay", "capacitor",
        "door hinge", "hinge", "shelf bracket", "ice bin", "dispenser", "control board",
        "defrost timer", "timer", "handle", "door handle", "cold control", "overload",
        "wire harness", "harness", "filter", "water line", "ice dispenser", "auger",
        "auger motor", "fan blade", "drain pan", "drip pan", "power cord", "power cable", "cord",
    },
    "dishwasher": {
        "drain pump", "wash pump", "spray arm", "door gasket", "gasket", "door latch",
        "control board", "water inlet valve", "heating element", "thermostat",
        "timer", "rack", "roller", "basket", "detergent dispenser", "float switch",
        "door spring", "door hinge", "tub", "circulation pump", "fill hose", "drain hose",
        "hose", "chopper", "impeller", "sump", "door seal", "tine", "rack slide", "wheel",
        "power cord", "power cable", "cord",
    },
    "washer": {
        "drain pump", "water inlet valve", "door gasket", "gasket", "belt", "motor",
        "lid switch", "door latch", "control board", "agitator", "suspension rod",
        "shock absorber", "bearing", "seal", "tub", "drum", "capacitor",
        "pressure switch", "timer", "clutch", "coupler", "fill hose", "drain hose", "hose",
        "stator", "rotor", "shift actuator", "actuator", "power cord", "power cable", "cord",
    },
    "dryer": {
        "heating element", "thermal fuse", "thermostat", "belt", "drum roller",
        "idler pulley", "motor", "door gasket", "gasket", "door switch", "control board",
        "moisture sensor", "igniter", "gas valve", "drum seal", "lint filter", "filter",
        "vent", "vent hose", "blower wheel", "wheel", "felt seal", "seal", "power cord",
        "power cable", "cord", "power cord kit", "terminal block",
    },
    "oven": {
        "heating element", "bake element", "broil element", "thermostat", "igniter",
        "door gasket", "gasket", "door hinge", "control board", "temperature sensor",
        "door spring", "oven rack", "rack", "burner cap", "burner grate", "gas valve",
        "door glass", "probe", "power cord", "power cable", "cord", "power cord kit", "terminal block",
    },
    "range": {
        "heating element", "bake element", "broil element", "thermostat", "igniter",
        "door gasket", "gasket", "door hinge", "control board", "temperature sensor",
        "burner cap", "burner grate", "gas valve", "drip pan", "coil element",
        "surface element", "knob", "power cord", "power cable", "cord", "power cord kit", "terminal block",
    },
    "microwave": {
        "magnetron", "diode", "capacitor", "door switch", "turntable motor",
        "turntable tray", "turntable", "control board", "fan motor", "light bulb", "door gasket",
        "waveguide cover", "high voltage transformer", "fuse", "latch", "power cord", "power cable", "cord",
    },
    "freezer": {
        "compressor", "thermostat", "door gasket", "gasket", "fan motor",
        "defrost heater", "defrost thermostat", "start relay", "control board",
        "door hinge", "shelf", "basket", "key", "power cord", "power cable", "cord",
    },
    "ice maker": {
        "ice maker module", "water inlet valve", "ice bin", "auger motor",
        "evaporator", "thermostat", "control board", "water filter", "water line", "tubing",
        "power cord", "power cable", "cord",
    },
    "air conditioner": {
        "compressor", "fan motor", "capacitor", "thermostat", "filter", "air filter",
        "control board", "relay", "contactor", "evaporator coil", "condenser coil",
        "drain pan", "drain pump", "remote", "exhaust hose", "power cord", "power cable", "cord",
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
        model_number / part_number – written if source is verified or key missing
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
            existing_appliance = memory["entities"].get("appliance")
            if existing_appliance and existing_appliance.lower() != value.lower():
                logger.info(f"Appliance changed from '{existing_appliance}' to '{value}' — clearing stale model_number, part_number, part_type, and symptoms.")
                memory["entities"]["model_number"] = None
                memory["entities"]["part_number"] = None
                memory["entities"]["part_type"] = []
                memory["symptoms"] = []
                memory["diagnostic_round"] = 0
                memory["questions_asked"] = []
                memory["answers"] = []
                memory["stage"] = "intake"
            memory["entities"]["appliance"] = value

        elif key == "brand":
            existing_brand = memory["entities"].get("brand")
            if existing_brand and existing_brand.lower() != value.lower():
                logger.info(f"Brand changed from '{existing_brand}' to '{value}' — clearing stale model_number and part_number.")
                memory["entities"]["model_number"] = None
                memory["entities"]["part_number"] = None
            memory["entities"]["brand"] = value

        else:
            if source == "verified":
                memory["entities"][key] = value
            elif key in memory["entities"] and not memory["entities"].get(key):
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
        is_universal = any(u in pt_lower or pt_lower in u for u in UNIVERSAL_PARTS)
        if is_universal:
            continue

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
        is_universal = any(u in pt_lower or pt_lower in u for u in UNIVERSAL_PARTS)
        is_compatible = is_universal or any(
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

    old_model = (old_entities.get("model_number") or "").strip().lower()
    new_model = (new_entities.get("model_number") or "").strip().lower()
    old_part = (old_entities.get("part_number") or "").strip().lower()
    new_part = (new_entities.get("part_number") or "").strip().lower()

    same_model_or_part = bool(
        (old_model and (new_model == old_model or not new_model)) or
        (old_part and (new_part == old_part or not new_part))
    )
    has_locked_part = bool((old_part or old_model) and not same_model_or_part)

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
        old_b = changes['brand'][0]
        old_b_str = f"from **{old_b.title()}** " if old_b else ""
        new_b = changes['brand'][1].title()
        message = (
            f"I noticed the brand changed {old_b_str}to **{new_b}**. "
            f"Would you like to start fresh for the {new_ctx or new_b}, "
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


def handle_entity_change_request(user_message: str, memory: dict) -> dict | None:
    """
    Detects explicit requests from the user to change, reset, or switch an entity
    (brand, model_number, appliance, part_type) or start over the conversation completely.

    Returns a response dict if handled, or None if no explicit entity change request.
    """
    msg = user_message.lower().strip()

    # 1. Global Reset / Start Over
    if re.search(r"\b(start\s+over|start\s+fresh|reset\s+all|reset\s+chat|clear\s+session|start\s+new\s+chat|reset\s+conversation)\b", msg) or msg in ("reset", "start over", "start fresh"):
        memory["entities"] = copy.deepcopy(DEFAULT_MEMORY["entities"])
        memory["symptoms"] = []
        memory["stage"] = "intake"
        memory["intent"] = None
        memory["diagnostic_round"] = 0
        memory["questions_asked"] = []
        memory["answers"] = []
        memory["pending_context_switch"] = None

        response_text = "Got it! I've reset the conversation. Tell me your appliance issue, model number, brand, or part number."
        return {
            "response": response_text,
            "intent": "product_search",
            "stage": "intake",
            "entity_reset": True,
            "field": "all",
            "suggestions": [
                {
                    "question": "What appliance are you working with?",
                    "options": ["Refrigerator", "Washer", "Dryer", "Dishwasher", "Oven / Range", "Other"]
                }
            ],
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"]
        }

    ALTER_VERBS = r"(?:change|update|modify|alter|switch|replace|edit|reset|different|instead|wrong|incorrect|new|fresh)"

    # 2. Brand Change / Update Request
    is_brand_change = bool(
        re.search(fr"\b{ALTER_VERBS}\s+(?:the|my|this|a|an)?\s*brand\b", msg) or
        re.search(r"\b(want|would\s+like)\s+to\s+(?:change|update|modify|alter|switch|replace|edit|reset)\s+(?:the|my|this|a|an)?\s*brand\b", msg) or
        re.search(r"\buse\s+(?:a\s+different\s+|another\s+)?brand\b", msg) or
        re.search(r"\bbrand\s+(is\s+)?(wrong|incorrect|different)\b", msg)
    )

    # 3. Model Number Change / Update Request
    is_model_change = bool(
        re.search(fr"\b{ALTER_VERBS}\s+(?:the|my|this|a|an)?\s*(model\s*number|model\s*no|model#|model)\b", msg) or
        re.search(r"\b(want|would\s+like)\s+to\s+(?:change|update|modify|alter|switch|replace|edit|reset)\s+(?:the|my|this|a|an)?\s*(model\s*number|model\s*no|model#|model)\b", msg) or
        re.search(r"\buse\s+(?:a\s+different\s+|another\s+)?model\b", msg) or
        re.search(r"\bmodel\s+(is\s+)?(wrong|incorrect|different)\b", msg)
    )

    # 4. Appliance Change / Update Request
    is_appliance_change = bool(
        re.search(fr"\b{ALTER_VERBS}\s+(?:the|my|this|a|an)?\s*(appliance|machine|device)\b", msg) or
        re.search(r"\b(want|would\s+like)\s+to\s+(?:change|update|modify|alter|switch|replace|edit|reset)\s+(?:the|my|this|a|an)?\s*(appliance|machine|device)\b", msg) or
        re.search(r"\b(change|update|switch|replace|alter|modify)\s+(?:appliance\s+)?(?:to\s+a\s+|to\s+)?(refrigerator|fridge|washer|washing\s+machine|dryer|dishwasher|oven|range|freezer|microwave|ice\s+maker|air\s+conditioner)\b", msg) or
        re.search(r"\buse\s+(?:a\s+different\s+|another\s+)?appliance\b", msg) or
        re.search(r"\bappliance\s+(is\s+)?(wrong|incorrect|different)\b", msg)
    )

    # 5. Part Type Change / Update Request
    is_part_change = bool(
        re.search(fr"\b{ALTER_VERBS}\s+(?:the|my|this|a|an)?\s*(part\s*type|part|component)\b", msg) or
        re.search(r"\b(want|would\s+like)\s+to\s+(?:change|update|modify|alter|switch|replace|edit|reset)\s+(?:the|my|this|a|an)?\s*(part\s*type|part|component)\b", msg) or
        re.search(r"\buse\s+(?:a\s+different\s+|another\s+)?part\b", msg) or
        re.search(r"\bpart\s+(is\s+)?(wrong|incorrect|different)\b", msg)
    )

    if not (is_brand_change or is_model_change or is_appliance_change or is_part_change):
        return None

    # ===== Handle Brand Change =====
    if is_brand_change:
        new_brand = validate_brand(msg)
        if new_brand:
            memory["entities"]["brand"] = new_brand
            memory["entities"]["model_number"] = None
            memory["entities"]["part_number"] = None
            memory["stage"] = "intake"
            response_text = f"Got it! I've updated your brand to **{new_brand.title()}**. What model number or part can I help you find?"
            suggestions = []
        else:
            memory["entities"]["brand"] = None
            memory["entities"]["model_number"] = None
            memory["entities"]["part_number"] = None
            memory["stage"] = "intake"
            response_text = "Sure! What brand is your appliance?"
            suggestions = [{
                "question": "What brand is your appliance?",
                "options": ["Samsung", "Whirlpool", "GE", "LG", "Maytag", "Other"]
            }]

        return {
            "response": response_text,
            "intent": memory.get("intent") or "product_search",
            "stage": memory.get("stage", "intake"),
            "entity_reset": True,
            "field": "brand",
            "suggestions": suggestions,
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"]
        }

    # ===== Handle Model Change =====
    if is_model_change:
        codes = detect_alphanumeric_codes(user_message)
        new_model = codes.get("model_number")
        if new_model:
            memory["entities"]["model_number"] = new_model
            memory["entities"]["part_number"] = None
            response_text = f"Got it! Updated model number to **{new_model}**. What part or issue can I help you find?"
            suggestions = []
        else:
            memory["entities"]["model_number"] = None
            memory["entities"]["part_number"] = None
            response_text = "Sure! What is your appliance's model number?"
            suggestions = []

        return {
            "response": response_text,
            "intent": memory.get("intent") or "product_search",
            "stage": memory.get("stage", "intake"),
            "entity_reset": True,
            "field": "model_number",
            "suggestions": suggestions,
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"]
        }

    # ===== Handle Appliance Change =====
    if is_appliance_change:
        new_appliance = detect_appliance_mention(msg)
        if new_appliance:
            memory["entities"] = copy.deepcopy(DEFAULT_MEMORY["entities"])
            memory["entities"]["appliance"] = new_appliance
            memory["symptoms"] = []
            memory["stage"] = "intake"
            memory["intent"] = None
            response_text = f"Got it! Switched appliance to **{new_appliance.title()}**. What brand, model number, or issue can I help you with?"
            suggestions = []
        else:
            memory["entities"] = copy.deepcopy(DEFAULT_MEMORY["entities"])
            memory["symptoms"] = []
            memory["stage"] = "intake"
            memory["intent"] = None
            response_text = "Sure! What appliance type are you working with?"
            suggestions = [{
                "question": "What appliance type are you working with?",
                "options": ["Refrigerator", "Washer", "Dryer", "Dishwasher", "Oven / Range", "Other"]
            }]

        return {
            "response": response_text,
            "intent": "product_search",
            "stage": "intake",
            "entity_reset": True,
            "field": "appliance",
            "suggestions": suggestions,
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"]
        }

    # ===== Handle Part Type Change =====
    if is_part_change:
        memory["entities"]["part_type"] = []
        memory["symptoms"] = []

        part_suggestions_map = {
            "refrigerator": ["Water Filter", "Ice Maker", "Door Gasket", "Compressor", "Fan Motor", "Other"],
            "dishwasher":   ["Drain Pump", "Spray Arm", "Door Gasket", "Door Latch", "Control Board", "Other"],
            "washer":       ["Drain Pump", "Water Inlet Valve", "Belt", "Door Gasket", "Motor", "Other"],
            "dryer":        ["Heating Element", "Thermal Fuse", "Belt", "Drum Roller", "Thermostat", "Motor", "Other"],
            "oven":         ["Heating Element", "Thermostat", "Door Gasket", "Igniter", "Control Board", "Other"],
            "range":        ["Heating Element", "Igniter", "Burner Cap", "Control Board", "Thermostat", "Other"],
            "microwave":    ["Magnetron", "Door Switch", "Turntable Motor", "Control Board", "Capacitor", "Other"],
            "freezer":      ["Compressor", "Door Gasket", "Thermostat", "Fan Motor", "Defrost Heater", "Other"],
        }
        appliance = (memory["entities"].get("appliance") or "").strip().lower()
        opts = part_suggestions_map.get(appliance)

        if opts:
            response_text = f"Sure! What part type do you need for your {appliance.title()}?"
            suggestions = [{
                "question": f"What part type do you need for your {appliance.title()}?",
                "options": opts
            }]
        else:
            response_text = "Sure! What part type or symptom are you looking for?"
            suggestions = []

        return {
            "response": response_text,
            "intent": memory.get("intent") or "product_search",
            "stage": memory.get("stage", "intake"),
            "entity_reset": True,
            "field": "part_type",
            "suggestions": suggestions,
            "products": [],
            "ai_suggestions": [],
            "entities": memory["entities"]
        }

    return None