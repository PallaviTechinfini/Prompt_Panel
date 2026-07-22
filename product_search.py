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

        # Search + collect hits per part_type separately so we can tag each
        # product with the specific part_type ("cause") it was found for.
        # A product can satisfy more than one part_type — we keep the first
        # match as its primary matched_part_type but track all matches too.
        seen: set = set()
        unique_products: list = []
        for pt in part_types:
            hits = search_parts_by_model_and_type(model_number, pt)
            for p in hits:
                if (p.get("product_type") or "").lower() != "part":
                    logger.debug(
                        f"execute_product_search: skipping non-Part product "
                        f"objectID={p.get('objectID')} type={p.get('product_type')}"
                    )
                    continue
                pid = p.get("objectID") or p.get("id") or str(p)
                if pid not in seen:
                    seen.add(pid)
                    p["matched_part_type"] = pt
                    p["matched_part_types"] = [pt]
                    unique_products.append(p)
                else:
                    # Already collected under an earlier part_type — record
                    # this as an additional match without duplicating the card.
                    for existing_p in unique_products:
                        existing_pid = existing_p.get("objectID") or existing_p.get("id") or str(existing_p)
                        if existing_pid == pid and pt not in existing_p.get("matched_part_types", []):
                            existing_p["matched_part_types"].append(pt)
                            break

        unique_products = enrich_with_availability(unique_products)

        # Re-index products by part_type (post-enrichment) so AI suggestions
        # can be generated and tagged per-cause instead of one mixed batch.
        products_by_part_type: dict[str, list] = {pt: [] for pt in part_types}
        for p in unique_products:
            for pt in p.get("matched_part_types", [p.get("matched_part_type")]):
                if pt in products_by_part_type:
                    products_by_part_type[pt].append(p)

        all_ai_suggestions: list = []
        for pt in part_types:
            pt_entities = {**entities, "part_type": pt}
            pt_suggestions = generate_ai_product_suggestions(
                pt_entities, products_by_part_type.get(pt, []),
                session_id=session_id, message_id=message_id,
                selected_model=selected_model, symptom_context=symptom_context,
            )
            for s in pt_suggestions:
                s["matched_part_type"] = pt
            all_ai_suggestions.extend(pt_suggestions)

        parts_label = ", ".join(part_types)
        return (
            unique_products,
            f"Here are compatible **{parts_label}** parts for model **{model_number}**.",
            all_ai_suggestions,
        )

    # 3. Model only
    if model_number:
        products = search_by_model_number(model_number)
        return products, f"Here is information for model **{model_number}**.", []

    return [], "I need a bit more information to find the right parts.", []