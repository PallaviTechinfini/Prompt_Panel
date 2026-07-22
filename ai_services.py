"""
ai_services.py — All OpenAI-powered logic: intent/entity detection,
troubleshooting & product-search conversational flows, and AI-generated
product suggestions (catalog ranking + live web search).
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from config import Config
import database as db

logger = logging.getLogger(__name__)

openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)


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

SESSION MEMORY (includes every symptom and answer the user has given so far):
{json.dumps(memory, indent=2)}

LATEST USER MESSAGE:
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

════════════════════════════════════════
DIAGNOSIS — RE-EVALUATE FROM SCRATCH EVERY ROUND
════════════════════════════════════════
Look at ALL symptoms gathered so far in SESSION MEMORY (the "symptoms" list
and every question/answer already exchanged) — not just the latest message.
Every round, re-derive your best-guess faulty part(s) using the FULL picture,
and OVERWRITE your previous guess rather than just adding to it:

  - If a newly-learned symptom makes an earlier guess unlikely, DROP that
    part from likely_parts.
  - If a newly-learned symptom points to a more specific or different part,
    REPLACE the earlier, more generic guess with it.
  - Example: "refrigerator not cooling" alone → compressor, thermostat,
    evaporator fan motor are all reasonable. If the user then adds "it's
    leaking water" and "there's frost buildup", those two details point much
    more specifically at a failed door gasket / defrost heater / clogged
    defrost drain — the compressor and evaporator fan motor should usually
    be dropped unless something else still supports them.

Typical symptom → part starting points (refine from here, don't just apply blindly):
  - not cooling → compressor, thermostat, evaporator fan motor
  - not draining → drain pump, drain hose blockage
  - not filling → water inlet valve, pressure switch
  - not spinning → motor, belt, lid switch, capacitor
  - leaking → door gasket, drain hose, pump seal, water inlet valve
  - frost / ice buildup → defrost heater, defrost thermostat, defrost timer, door gasket
  - not heating → heating element, thermal fuse, igniter
  - noise → fan motor, bearing, belt, compressor

likely_parts:
  - Return 2–4 parts MAX, ordered from MOST to LEAST likely given everything known.
  - This list REPLACES whatever was guessed in earlier rounds — always return your
    complete current best guess, not just newly-added parts.

causes:
  - One descriptive entry PER part in likely_parts, in the same most-to-least-likely order.
  - Each entry must start with the part name in bold, e.g. "**Drive Belt** — ..."
    followed by a FULL descriptive paragraph (aim for 4–7 sentences, not
    just one or two) written in the style of a real repair-guide article,
    covering ALL of the following:
      1. What the part does / where it's physically located in the appliance.
      2. HOW that part failing produces the symptoms described (not just
         "this part could be faulty") — explicitly reference which
         symptom(s) the user reported that make this part a likely (or
         less likely) culprit.
      3. What else should be checked/verified BEFORE concluding this part
         needs replacing (e.g. related components, tensioners, connections,
         or other parts that could cause the same symptom and should be
         ruled out first).
  - Written so a non-technical homeowner can read it and understand why this
    part — specifically — is the suspected cause, not just that "something
    is wrong."
  - Example shape (for a washer drive belt, do NOT copy verbatim — write
    fresh content specific to the actual part/appliance/symptoms):
    "**Drive Belt** — The drive belt connects the drive motor to the
    transmission or wash basket. If your washer does not spin, the belt may
    be worn, slipping, or broken. Before replacing it, verify that any belt
    tensioning device (like an idler pulley) moves freely, that the
    transmission pulley turns freely in both directions, and that nothing is
    blocking the agitator or basket. Also check for oil or water leakage
    onto the belt or pulley area, since that can cause slipping even when
    the belt itself is fine."

how_to_fix:
  - One entry PER part in likely_parts, SAME ORDER, SAME LENGTH as "causes"
    and "likely_parts" — index i of how_to_fix must correspond to index i
    of likely_parts/causes.
  - Each entry is an ARRAY of 3–6 short, plain-English, numbered-style
    inspection/repair steps a homeowner with basic tools can follow —
    mirroring a real repair-guide "How to tell if the {{part}} needs
    replacing:" checklist. Example shape for a washer drive belt:
      [
        "Before beginning, unplug your washing machine and then remove the cabinet/access panel.",
        "Find and remove the drive belt. To remove it, disconnect the clamps holding it in place — it will be connected to the drive motor.",
        "Looking for any signs of fraying, burning, wear, or damage, visually inspect your drive belt.",
        "If you find any of the symptoms above, you need a [replacement drive belt](https://www.partselect.com/{{Appliance}}-{{Part-Type}}.htm)."
      ]
  - Step 1 should almost always be a safety step (unplug / disconnect power / turn off water supply) when relevant to the part.
  - Middle steps: where to find the part, how to access it (what needs to come off first, if anything), and what specifically to look/listen/test for to confirm it's actually the fault.
  - LAST step should point at getting a replacement if the inspection confirms the part is bad, and MUST end with a markdown link in the
    exact form "[replacement {{part name}}](https://www.partselect.com/{{Appliance}}-{{Part-Type}}.htm)" — this is a general category
    page link, NOT a specific product recommendation (do not recommend a specific product/SKU here, that happens separately). Build the URL by
    title-casing the appliance (e.g. "Washer") and the part type as a hyphenated category name (e.g. "Belts", "Door-Gaskets", "Drain-Pumps").
  - Keep each step to ONE short sentence. No markdown bold inside steps (the link in the last step is the only markdown allowed).
  - If you cannot give a meaningfully specific inspection process for a part, still return your best general 3–4 step version rather than an empty array.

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
  "likely_parts": ["most likely part", "next likely part"],
  "causes": [
    "**Most Likely Part** — full multi-sentence explanation: what the part does/where it sits, how it failing produces the reported symptom(s), and what else to verify before concluding it needs replacing.",
    "**Next Likely Part** — same full explanation format."
  ],
  "how_to_fix": [
    ["step 1 for most likely part", "step 2", "step 3", "step 4"],
    ["step 1 for next likely part", "step 2", "step 3"]
  ],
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
            "how_to_fix": [],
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

def generate_ai_product_suggestions(entities: dict, products: list, *, session_id: str | None = None, message_id: int | None = None, selected_model: str = "gpt-4o", symptom_context: str = "") -> list:
    """
    Always returns two sections of suggestions:
      1. Catalog picks  — top 3 ranked from Algolia results (when available)
      2. AI suggestions — 2-3 web-search-based alternatives (always, regardless of catalog)

    Each returned suggestion includes a short descriptive explanation
    (short_reason) of what the part does and why it fits — not just a
    one-line "this matches" note. When symptom_context is provided (e.g.
    from a troubleshooting conversation), the explanation ties the part
    back to the specific symptom(s) the customer described.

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

    symptom_context = (symptom_context or "").strip()
    symptom_block = (
        f"- Reported symptoms: {symptom_context}\n"
        if symptom_context
        else ""
    )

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
{symptom_block}
Available products:
{json.dumps(compact, indent=2)}

Pick the TOP 3 most relevant products for this customer.

For "short_reason", write a FULL descriptive paragraph (aim for 4–7
sentences, not just one or two), in the style of a real repair-guide
article, covering:
  1. What the part does / where it sits in the appliance.
  2. Why THIS product is a good fit{" — tie it back to the reported symptom(s) above, explaining how this specific part addresses what the customer is experiencing" if symptom_context else " for the requested part type and model"}.
  3. What else is worth checking/verifying before replacing it (related
     components, connections, or other likely causes of the same symptom).
Avoid generic filler like "this is the best match" with no detail — give
the customer the kind of clear, concrete explanation they'd find in a real
troubleshooting guide.

Return ONLY valid JSON array, no markdown:
[
  {{
    "index": 0,
    "name": "Short display name",
    "part_number": "SKU here",
    "short_reason": "Full multi-sentence description: what the part does, why it fits this case, and what else to verify before replacing it",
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
{symptom_block}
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
DESCRIPTION REQUIREMENTS for "short_reason":
════════════════════════════════════════
Write a FULL descriptive paragraph (aim for 4–7 sentences, not just one or
two), in the style of a real repair-guide article. Include:
  1. What the part does / where it's located in the appliance.
  2. Why it's relevant here{" — specifically how it relates to the reported symptom(s) above" if symptom_context else ""}.
  3. What else is worth checking/verifying before concluding this part
     needs replacing (related components, connections, or other likely
     causes of the same symptom).
  4. A brief mention of the retailer page that confirms it fits model {model_num}.
End the paragraph with a markdown link in the exact form
"[replacement {part_type}]({{search_url}})" (using the same URL you put in
"search_url" below) so the customer has a direct, clickable way to act on it.
Give the customer a clear, concrete point of reference — avoid vague filler
like "this part is compatible" with no explanation of what it actually does.

════════════════════════════════════════
OUTPUT FORMAT — return ONLY this JSON array:
════════════════════════════════════════
[
  {{
    "name": "<exact part name as shown on retailer page>",
    "part_number": "<exact part number, character-for-character from retailer page>",
    "vendor": "<retailer name: PartSelect | RepairClinic | AppliancePartsPros | Encompass | etc.>",
    "model_confirmed": true,                                                                                                                                                                                
    "short_reason": "<full multi-sentence description: what the part does, why it's relevant here, what else to verify before replacing, retailer confirmation, ending with a [replacement {part_type}](url) markdown link>",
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