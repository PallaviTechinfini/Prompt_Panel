"""
OEM Appliance Assistant — app.py
Flask backend powering three intents: troubleshooting, product_search, fallback.

This is the thin Flask/routing layer. Business logic lives in:
  - algolia.py            → Algolia search/catalog helpers
  - encompass_service.py  → Encompass availability lookups
  - shopify_service.py    → Shopify order lookup + cart operations
  - entities.py           → session-memory defaults, brand/appliance
                             constants, entity extraction + context switching
  - ai_services.py        → OpenAI-powered intent detection & conversational
                             flows + AI product suggestions
  - product_search.py     → orchestrates Algolia + availability + AI
                             suggestions into a single product search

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
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from flask import Flask, jsonify, render_template, request, session, Response, stream_with_context
from flask_cors import CORS
from config import Config
import database as db
import os
from dotenv import load_dotenv
load_dotenv()


from algolia import (
    algolia_index,
    get_sample_model_numbers,
    verify_with_algolia,
    _parse_models_from_meta,
)
from encompass_service import enrich_with_availability
from shopify_service import (
    lookup_shopify_orders_graphql,
    format_order_response,
    _create_cart,
    _add_item_to_cart,
)
from entities import (
    DEFAULT_MEMORY,
    SKIP_ANSWER,
    validate_brand,
    detect_appliance_mention,
    detect_alphanumeric_codes,
    merge_entities,
    detect_context_switch,
    apply_context_switch,
    filter_parts_by_appliance,
    handle_entity_change_request,
)
from ai_services import (
    openai_client,
    detect_intent_and_entities,
    troubleshoot_ai,
    product_search_ai,
    generate_ai_product_suggestions,
)
from product_search import execute_product_search
from prompt_manager_app import prompt_manager_bp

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

app.register_blueprint(prompt_manager_bp)

# Sessions (and the conversation memory carried in them) auto-reset after
# 1 hour of inactivity — see setup_session() below.
SESSION_TIMEOUT = timedelta(hours=1)
app.config["PERMANENT_SESSION_LIFETIME"] = SESSION_TIMEOUT

db.init_db()   # create tables on startup if they don't exist

CORS(
    app,
    supports_credentials=True,
    origins=[
        "https://spark236.myshopify.com",
        "https://cfdb-150-129-146-122.ngrok-free.app",
    ],
)
BASE_URL = os.getenv("BASE_URL"," ")

# ---------------------------------------------------------------------------
# Session middleware
# ---------------------------------------------------------------------------
@app.before_request
def setup_session() -> None:
    now = datetime.now(timezone.utc)

    # Reset the whole session (including conversation memory) if the last
    # request was more than SESSION_TIMEOUT ago.
    last_active_raw = session.get("last_active")
    if last_active_raw:
        try:
            last_active = datetime.fromisoformat(last_active_raw)
            if now - last_active > SESSION_TIMEOUT:
                logger.info(
                    f"Session inactive for over {SESSION_TIMEOUT} — resetting session."
                )
                session.clear()
        except (ValueError, TypeError) as exc:
            logger.warning(f"Could not parse last_active timestamp ({exc}) — resetting session.")
            session.clear()

    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    if "memory" not in session:
        session["memory"] = copy.deepcopy(DEFAULT_MEMORY)

    session["last_active"] = now.isoformat()
    session.permanent = True


# ---------------------------------------------------------------------------
# Routes — pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    return render_template("ai_assistant/index.html",BASE_URL=BASE_URL)


@app.route("/compatibility-check")
def compatibility_page():
    return render_template("ai_assistant/compatibility.html",BASE_URL=BASE_URL)


@app.route("/prompt_panel")
@app.route("/prompt-panel")
@app.route("/prompt_manager")
@app.route("/prompt-manager")
@app.route("/prompt_panel.html")
def prompt_panel_page():
    return render_template("prompt_panel.html", BASE_URL=BASE_URL)



# ===========================================================================
# Helper: run a product search and make sure the user gets a clear
# "nothing found" message when BOTH Algolia products and the AI
# web-search suggestions come back empty.
#
# Re-running the *exact same* model/part-number/part-type search will
# obviously return the exact same "nothing found" result every time, so if
# we just parrot the same canned sentence back it looks like the bot is
# broken/stuck in a loop. Instead, once we've already told the user we
# found nothing for a given (part_number, model_number, part_type) combo,
# the next time that same combo comes up empty we switch to a follow-up
# message that pushes the conversation forward instead of repeating itself.
# ===========================================================================
NO_RESULTS_MESSAGE = (
    "I couldn't find any matching parts for that model/part number, and I "
    "wasn't able to find any suggestions online either. Could you double-check "
    "the model or part number, or share a bit more detail (brand, appliance "
    "type, or a description of the part) so I can try again?"
)

NO_RESULTS_FOLLOWUP_MESSAGE = (
    "I tried again, but I'm still not finding anything for that same model/part "
    "number — it's likely either not in our catalog or slightly mistyped. "
    "A couple of things that would help:\n"
    "- Double-check the model number against the appliance's rating plate/label\n"
    "- Tell me the brand and appliance type (e.g. \"Kenmore refrigerator\") so I can search more broadly\n"
    "- Or describe what the part looks like / what it does\n\n"
    "What would you like to try?"
)


def _product_search_key(entities: dict) -> tuple:
    """Build a hashable fingerprint of the fields that actually drive a
    product search, so we can tell whether this turn is re-running the
    same failed search as the previous turn."""
    part_type = entities.get("part_type") or []
    if isinstance(part_type, str):
        part_type = [part_type]
    return (
        (entities.get("part_number") or "").strip().lower(),
        (entities.get("model_number") or "").strip().lower(),
        tuple(sorted(p.strip().lower() for p in part_type)),
    )


def run_product_search(entities: dict, *, session_id: str, selected_model: str, memory: dict | None = None, symptom_context: str = ""):
    """Thin wrapper around execute_product_search that swaps in a clear
    'no results' message when there are zero products AND zero AI suggestions,
    and avoids repeating that exact same message verbatim if the user's next
    message re-triggers the identical failed search."""
    products, response_text, ai_suggestions = execute_product_search(
        entities, session_id=session_id, selected_model=selected_model, symptom_context=symptom_context
    )
    if not products and not ai_suggestions:
        search_key = _product_search_key(entities)
        if memory is not None and memory.get("last_no_results_key") == search_key:
            response_text = NO_RESULTS_FOLLOWUP_MESSAGE
        else:
            response_text = NO_RESULTS_MESSAGE
        if memory is not None:
            memory["last_no_results_key"] = search_key
    elif memory is not None:
        memory.pop("last_no_results_key", None)
    return products, response_text, ai_suggestions


# ===========================================================================
# CAUSES ↔ PRODUCTS GROUPING
# ===========================================================================
_CAUSE_TITLE_RE = re.compile(r"^\*\*(.+?)\*\*\s*[—\-:]*\s*(.*)$")


def _split_cause_text(cause_text: str) -> tuple[str, str]:
    """Split a cause string like '**Door Gasket** — explanation...' into
    (part_title, description). Falls back to using the whole string as the
    title if it isn't in the expected bold-prefixed format."""
    m = _CAUSE_TITLE_RE.match((cause_text or "").strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return (cause_text or "").strip(), ""


def build_causes_with_products(causes_raw: list, products: list, ai_suggestions: list, how_to_fix: list | None = None) -> list:
    """Groups each troubleshooting 'cause' (one per likely part) together
    with the products / AI suggestions that were generated for that same
    part_type, so the frontend can render a single "cause card" that
    explains the fault AND lists the parts that fix it — mirroring the
    'Direct Drive Motor Coupling' -> 'Start Your Repair Here' pattern.
    Products/suggestions are matched via the 'matched_part_type' tag set
    in product_search.py; anything that can't be matched to a specific
    cause is simply omitted here (it still appears in the flat
    products/ai_suggestions lists on the Catalog tab).

    how_to_fix: optional list of step-arrays from troubleshoot_ai's
    "how_to_fix" field, same order/length as causes_raw — zipped in by
    index as cause["steps"] so the frontend can render a numbered
    "How to inspect the X" checklist alongside the diagnosis."""
    how_to_fix = how_to_fix or []
    grouped = []
    for i, cause_text in enumerate(causes_raw or []):
        title, description = _split_cause_text(cause_text)
        title_lower = title.lower()

        matched_products = [
            p for p in (products or [])
            if title_lower in [t.lower() for t in (p.get("matched_part_types") or [p.get("matched_part_type", "")])]
        ]
        matched_ai = [
            s for s in (ai_suggestions or [])
            if (s.get("matched_part_type") or "").lower() == title_lower
        ]
        steps = how_to_fix[i] if i < len(how_to_fix) and isinstance(how_to_fix[i], list) else []

        grouped.append({
            "part_type": title,
            "description": description or cause_text,
            "raw_cause": cause_text,
            "products": matched_products,
            "ai_suggestions": matched_ai,
            "steps": steps,
        })
    return grouped


def generate_causes_ai_suggestions(
    entities: dict, causes_raw: list, likely_parts: list,
    *, session_id: str | None, message_id: int | None, selected_model: str,
    symptom_context: str = "", how_to_fix: list | None = None,
) -> tuple[list, list]:
    """Generic (web-search-only) AI suggestions per likely part, used when
    we have enough to diagnose likely causes but not yet enough (e.g. no
    model_number) to run a full Algolia catalog search. Keeps the AI
    Suggested tab populated with generic OEM part leads while the user
    finishes answering diagnostic questions, instead of sitting empty."""
    all_ai_suggestions: list = []
    for pt in likely_parts:
        pt_entities = {**entities, "part_type": pt}
        # products=[] → generate_ai_product_suggestions skips the catalog
        # ranking call (nothing to rank) and only runs the web-search branch.
        pt_suggestions = generate_ai_product_suggestions(
            pt_entities, [], session_id=session_id, message_id=message_id,
            selected_model=selected_model, symptom_context=symptom_context,
        )
        for s in pt_suggestions:
            s["matched_part_type"] = pt
        all_ai_suggestions.extend(pt_suggestions)

    causes_grouped = build_causes_with_products(causes_raw, [], all_ai_suggestions, how_to_fix)
    return all_ai_suggestions, causes_grouped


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
    # 2c. Check for explicit entity change/reset requests (e.g. "change brand",
    #     "change model", "change appliance", "start over")
    # -----------------------------------------------------------------------
    if not order_in_progress:
        change_res = handle_entity_change_request(user_message, memory)
        if change_res:
            logger.info(f"Explicit entity change request handled: field={change_res.get('field')}")
            session["memory"] = memory
            _save_turn(change_res["response"], change_res["intent"], [], [], suggestions=change_res.get("suggestions"))
            return jsonify(change_res)

    # -----------------------------------------------------------------------
    # 3. Detect alphanumeric codes + verify against Algolia
    # -----------------------------------------------------------------------
    verified_codes = {}
    if not order_in_progress:
        raw_detected = detect_alphanumeric_codes(user_message)
        verified_codes = verify_with_algolia(raw_detected)
        logger.info(f"Detected: {raw_detected} | Verified: {verified_codes}")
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
                products, response_text, ai_suggestions = run_product_search(entities, session_id=session_id, selected_model=selected_model, memory=memory)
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
    # 3c. Direct-to-Algolia short-circuit.
    #     If we already have a verified part_number, or a verified
    #     model_number together with a known part_type, skip the AI entirely
    #     (no intent classification, no troubleshoot/product_search AI call)
    #     and hit Algolia directly for the products.
    # -----------------------------------------------------------------------
    if not order_in_progress and not is_skip:
        _entities_now = memory["entities"]
        _part_types_now = _entities_now.get("part_type") or []
        if isinstance(_part_types_now, str):
            _part_types_now = [_part_types_now]
        _has_part_number = bool(_entities_now.get("part_number"))
        _has_model_and_part = bool(_entities_now.get("model_number")) and bool(_part_types_now)

        # Cheap, local (no AI call) check: does THIS message mention a brand
        # or appliance? If so, the leftover part_number/model_number in
        # memory may be stale/irrelevant to what the user is asking now —
        # don't blindly short-circuit on it. Let this fall through to the
        # full intent+entity flow below, which runs detect_context_switch
        # and can prompt the user before silently reusing an old part.
        _msg_brand = validate_brand(user_message)
        _msg_appliance = detect_appliance_mention(user_message)
        _new_brand_or_appliance_mentioned = bool(
            (_msg_brand and _msg_brand != (_entities_now.get("brand") or "").lower())
            or (_msg_appliance and _msg_appliance != (_entities_now.get("appliance") or "").lower())
        )

        if (_has_part_number or _has_model_and_part) and not _new_brand_or_appliance_mentioned:
            logger.info(
                "Direct-to-Algolia short-circuit triggered "
                f"(part_number={_entities_now.get('part_number')}, "
                f"model_number={_entities_now.get('model_number')}, "
                f"part_type={_part_types_now}) — skipping AI intent/entity detection."
            )
            memory["intent"] = "product_search"
            memory["stage"] = "show_products"
            products, response_text, ai_suggestions = run_product_search(
                _entities_now, session_id=session_id, selected_model=selected_model, memory=memory
            )
            session["memory"] = memory
            _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": "show_products",
                "suggestions": [],
                "products": products,
                "ai_suggestions": ai_suggestions,
                "entities": _entities_now,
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

        # Don't downgrade or switch a troubleshooting intent while user is in active diagnostic flow
        if memory.get("intent") == "troubleshooting" and memory.get("stage") in ("diagnose", "analyze", "intake") and not extracted.get("part_type"):
            logger.info(f"Intent kept as 'troubleshooting' during diagnostic flow (AI returned '{new_intent}')")
        elif new_intent == "fallback" and memory.get("intent") in ("product_search", "troubleshooting", "order_inquiry"):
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

        # Combine AI-extracted entities + verified alphanumeric codes for context-switch detection
        this_turn_entities = {**extracted}
        for key in ["part_number", "model_number"]:
            if verified_codes.get(key):
                this_turn_entities[key] = verified_codes[key]

        # -------------------------------------------------------------------
        # 4b. Context-switch detection
        # -------------------------------------------------------------------
        if not memory.get("pending_context_switch"):
            switch_info = detect_context_switch(memory, this_turn_entities, user_message)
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

        memory = merge_entities(memory, extracted, source="ai")
        if verified_codes:
            memory = merge_entities(memory, verified_codes, source="verified")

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
        # Record Q&A turn history if a question was previously asked
        questions_asked = memory.get("questions_asked") or []
        if questions_asked:
            last_q = questions_asked[-1]
            qa_history = memory.setdefault("qa_history", [])
            qa_history.append({"question": last_q, "answer": user_message})

        ai_result = troubleshoot_ai(memory, user_message, sample_models, session_id=session_id, model=selected_model)
        logger.info(f"Troubleshoot AI result: {ai_result}")

        memory = merge_entities(memory, ai_result.get("entities") or {})

        raw_likely_parts = ai_result.get("likely_parts") or []
        appliance = memory.get("entities", {}).get("appliance")
        likely_parts = filter_parts_by_appliance(appliance, raw_likely_parts)

        if likely_parts:
            memory["entities"]["part_type"] = list(dict.fromkeys(likely_parts))
        else:
            memory["entities"]["part_type"] = []

        for q in ai_result.get("questions") or []:
            q_text = q.get("question", "")
            if q_text and q_text not in memory["questions_asked"]:
                memory["questions_asked"].append(q_text)

        # Enforce hard cap of 5 questions asked
        if len(memory.get("questions_asked", [])) >= 5:
            logger.info("Maximum 5 questions cap reached. Stopping diagnostic questions.")
            memory["stage"] = "recommend_part"
            suggestions_to_return = []
        else:
            suggestions_to_return = ai_result.get("questions") or []

        if memory.get("stage") in ("diagnose", "analyze"):
            memory["diagnostic_round"] += 1

        if ai_result.get("stage"):
            memory["stage"] = ai_result["stage"]

        model_number = entities.get("model_number")
        part_types = memory["entities"].get("part_type") or []
        if isinstance(part_types, str):
            part_types = [part_types]

        causes_raw = ai_result.get("causes") or []
        how_to_fix = ai_result.get("how_to_fix") or []
        if len(causes_raw) > len(likely_parts):
            causes_raw = causes_raw[:len(likely_parts)]
        if len(how_to_fix) > len(likely_parts):
            how_to_fix = how_to_fix[:len(likely_parts)]

        if model_number and part_types and memory["stage"] in ("recommend_part", "analyze"):
            logger.info("Switching intent → product_search (have model + part_type).")
            memory["intent"] = "product_search"
            memory["stage"] = "show_products"
            symptom_context = ", ".join(memory.get("symptoms") or [])
            products, response_text, ai_suggestions = run_product_search(memory["entities"], session_id=session_id, selected_model=selected_model, memory=memory, symptom_context=symptom_context)
            session["memory"] = memory
            _save_turn(response_text, "product_search", products, ai_suggestions, suggestions=[])
            causes_grouped = build_causes_with_products(causes_raw, products, ai_suggestions, how_to_fix)
            return jsonify({
                "response": response_text,
                "intent": "product_search",
                "stage": "show_products",
                "suggestions": [],
                "products": products,
                "ai_suggestions": ai_suggestions,
                "entities": memory["entities"],
                "causes": causes_raw,
                "causes_grouped": causes_grouped,
                "likely_parts": likely_parts,
            })

        session["memory"] = memory
        resp_text = ai_result.get("response", "")
        _save_turn(resp_text, "troubleshooting", [], [], suggestions=suggestions_to_return)

        ai_suggestions: list = []
        causes_grouped: list = []
        if causes_raw and likely_parts and memory["stage"] in ("recommend_part", "analyze"):
            symptom_context = ", ".join(memory.get("symptoms") or [])
            ai_suggestions, causes_grouped = generate_causes_ai_suggestions(
                memory["entities"], causes_raw, likely_parts,
                session_id=session_id, message_id=None, selected_model=selected_model,
                symptom_context=symptom_context, how_to_fix=how_to_fix,
            )

        return jsonify({
            "response": resp_text,
            "intent": "troubleshooting",
            "stage": memory["stage"],
            "suggestions": suggestions_to_return,
            "products": [],
            "ai_suggestions": ai_suggestions,
            "entities": memory["entities"],
            "causes": causes_raw,
            "causes_grouped": causes_grouped,
            "likely_parts": likely_parts,
        })

    # ===== PRODUCT SEARCH =====
    if intent == "product_search":

        has_part_number = bool(entities.get("part_number"))
        has_model_and_part = bool(entities.get("model_number")) and bool(entities.get("part_type"))

        if has_part_number or has_model_and_part:
            products, response_text, ai_suggestions = run_product_search(entities, session_id=session_id, selected_model=selected_model, memory=memory)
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
            products, response_text, ai_suggestions = run_product_search(entities, session_id=session_id, selected_model=selected_model, memory=memory)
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
    return render_template("ai_assistant/analytics.html",BASE_URL=BASE_URL)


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
    debug_mode = os.getenv('FLASK_DEBUG', '0') == '1'
    # -------------------------------------------------------------------------
    # For development only. In production use gunicorn or waitress:
    #
    #   gunicorn -w 4 --threads 2 -b 0.0.0.0:5000 app:app
    #
    # or on Windows:
    #   pip install waitress
    #   waitress-serve --port=5000 app:app
    # -------------------------------------------------------------------------
    app.run(debug=debug_mode, port=int(os.getenv('PORT', '5001')))