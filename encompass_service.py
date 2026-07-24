"""
encompass_service.py — Encompass inventory/availability lookups.
"""

import os
from dotenv import load_dotenv
import logging
import requests
from concurrent.futures import ThreadPoolExecutor
from config import Config

load_dotenv()

logger = logging.getLogger(__name__)

ENCOMPASS_URL = Config.ENCOMPASS_URL
JSONUSER = os.getenv("JSONUSER")
JSONPASSWORD = os.getenv("JSONPASSWORD")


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
        res_json = res.json()
        logger.info(f"Encompass raw response for basePN={barcode!r}: {res_json}")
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
            try:
                if i >= limit:
                    product["availability"] = {"status": "not_checked"}
                    return
                barcode = product.get("barcode")
                if not barcode:
                    product["availability"] = {"status": "no_barcode"}
                    return
                availability = get_encompass_availability(barcode)
                logger.info(f"Encompass result for barcode={barcode!r} (sku={product.get('sku')!r}): {availability}")
                product["availability"] = availability
            except Exception as exc:
                logger.error(f"_fetch_one failed for product sku={product.get('sku')!r} barcode={product.get('barcode')!r}: {exc}")
                product["availability"] = {"status": "error"}

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(_fetch_one, enumerate(enriched)))

    # def _fetch_one(args):
    #     i, product = args
    #     if i >= limit:
    #         product["availability"] = {"status": "not_checked"}
    #         return
    #     barcode = product.get("barcode")
    #     if not barcode:
    #         product["availability"] = {"status": "no_barcode"}
    #         return
    #     availability = get_encompass_availability(barcode)
    #     if availability["status"] == "out_of_stock" and product.get("inventory_available"):
    #         availability["status"] = "out_of_stock"
    #     product["availability"] = availability

    # with ThreadPoolExecutor(max_workers=8) as executor:
    #     executor.map(_fetch_one, enumerate(enriched))

    return enriched