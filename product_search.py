"""
product_search.py — Executes the correct Algolia query based on whichever
entities (part number / model number / part type) are known, enriches
results with live availability, and layers on AI product suggestions.
"""

import logging

from algolia import search_by_part_number, search_by_model_number, search_parts_by_model_and_type
from encompass_service import enrich_with_availability
from ai_services import generate_ai_product_suggestions

logger = logging.getLogger(__name__)


# ===========================================================================
# PRODUCT SEARCH EXECUTION
# ===========================================================================

def execute_product_search(
    entities: dict,
    *,
    session_id: str | None = None,
    message_id: int | None = None,
    selected_model: str = "gpt-4o",
    symptom_context: str = "",
) -> tuple[list, str, list]:
    """
    Executes the correct Algolia query based on available entities.
    Returns (products_list, response_message, ai_suggestions).
    Priority: part_number > model+part_type > model_only > general

    symptom_context: optional free-text summary of the symptoms/diagnosis
    that led here (e.g. from a troubleshooting conversation). When provided,
    it's passed through to generate_ai_product_suggestions() so the
    per-product descriptions can explain WHY a part fits what the customer
    is actually experiencing, not just that it matches the model/part type.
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
        ai_suggestions = generate_ai_product_suggestions(
            entities, products, session_id=session_id, message_id=message_id,
            selected_model=selected_model, symptom_context=symptom_context,
        )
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
        ai_suggestions = generate_ai_product_suggestions(
            entities, unique_products, session_id=session_id, message_id=message_id,
            selected_model=selected_model, symptom_context=symptom_context,
        )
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