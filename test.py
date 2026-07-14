# from algoliasearch.search_client import SearchClient
# from config import Config

# client = SearchClient.create(Config.ALGOLIA_APP_ID, Config.ALGOLIA_API_KEY)
# index = client.init_index(Config.ALGOLIA_INDEX_NAME)

# sku = "SHE7PT55UC/07".strip().upper()

# # Step 1: search normally
# res = index.search(sku, {"hitsPerPage": 20})
# hits = res.get("hits", [])

# # Step 2: exact match filtering (IMPORTANT)
# exact_hits = []

# for h in hits:
#     # check top-level sku
#     if h.get("sku") and h.get("sku").strip().upper() == sku:
#         exact_hits.append(h)
#         continue

#     # check inside variants (fallback)
#     for v in h.get("variants", []):
#         if v.get("sku") and v.get("sku").strip().upper() == sku:
#             exact_hits.append(h)
#             break

# # Step 3: use exact if found, else fallback
# final_hits = exact_hits if exact_hits else hits

# # Output
# if not final_hits:
#     print("❌ No results found")
# else:
#     for hit in final_hits:
#         print("Title:", hit.get("title"))
#         print("SKU:", hit.get("sku"))
#         print("-" * 40)

# “LG WT7300CW drain pump”

from algoliasearch.search_client import SearchClient
from config import Config
import json

client = SearchClient.create(
    Config.ALGOLIA_APP_ID,
    Config.ALGOLIA_API_KEY
)

index = client.init_index(Config.ALGOLIA_INDEX_NAME)

webcat = "capacitor"
model_number = "7676049571"

page = 0
found = False

with open("algolia_results.txt", "w", encoding="utf-8") as file:

    while True:

        response = index.search("", {
            "filters": f'named_tags.webcat:"{webcat}"',
            "hitsPerPage": 1000,
            "page": page
        })

        hits = response.get("hits", [])

        print(f"Page {page} | Hits found: {len(hits)}")

        if len(hits) == 0:
            print("No records returned from Algolia.")
            break

        for hit in hits:

            models_raw = str(
                hit.get("meta", {})
                   .get("custom", {})
                   .get("models", "")
            )

            if model_number in models_raw:
                found = True

                file.write(f"Title: {hit.get('title','')}\n")
                file.write(f"SKU: {hit.get('sku','')}\n")
                file.write(f"Webcat: {hit.get('named_tags',{}).get('webcat','')}\n")
                file.write(f"Models: {models_raw}\n")
                file.write("-" * 50 + "\n")

        page += 1

        if page >= response.get("nbPages", 0):
            break

if found:
    print("✅ Matching records saved to algolia_results.txt")
else:
    print("❌ No matching model number found.")



# from algoliasearch.search_client import SearchClient
# from config import Config
# import json
# import re

# client = SearchClient.create(Config.ALGOLIA_APP_ID, Config.ALGOLIA_API_KEY)
# index = client.init_index(Config.ALGOLIA_INDEX_NAME)

# webcat_input = "drain pump"
# model_number = "7676049571"

# # ─────────────────────────────────────────────
# # Step 1: Build a set of candidate webcat values
# # from the input string — tokens + known aliases
# # ─────────────────────────────────────────────

# # Maps common part-type words to their Shopify webcat variants
# WEBCAT_ALIASES = {
#     "pump":    ["Pump", "Pump | Motor", "Drain Pump", "Circulation Pump", "Wash Pump"],
#     "drain":   ["Drain Pump", "Pump | Motor"],
#     "motor":   ["Motor", "Pump | Motor", "Fan Motor", "Drive Motor"],
#     "filter":  ["Water Filter", "Air Filter", "Filter"],
#     "valve":   ["Water Inlet Valve", "Valve", "Gas Valve"],
#     "gasket":  ["Gasket", "Gasket | Seal", "Door Gasket"],
#     "seal":    ["Gasket | Seal", "Seal", "Door Gasket"],
#     "heater":  ["Heating Element", "Element"],
#     "element": ["Heating Element", "Element", "Bake Element", "Broil Element"],
#     "belt":    ["Belt", "Drive Belt"],
#     "fan":     ["Fan Motor", "Fan Blade", "Condenser Fan Motor", "Evaporator Fan Motor"],
#     "thermostat": ["Thermostat", "Temperature Control"],
#     "sensor":  ["Temperature Sensor", "Sensor"],
#     "switch":  ["Lid Switch", "Door Switch", "Pressure Switch"],
#     "bearing": ["Bearing", "Drum Bearing"],
#     "spring":  ["Door Spring", "Spring"],
#     "hinge":   ["Door Hinge", "Hinge"],
#     "latch":   ["Door Latch", "Latch"],
#     "board":   ["Control Board", "Electronic Control Board"],
#     "igniter": ["Igniter", "Oven Igniter"],
#     "relay":   ["Start Relay", "Relay"],
#     "fuse":    ["Thermal Fuse", "Fuse"],
#     "roller":  ["Drum Roller", "Roller"],
#     "drum":    ["Drum", "Drum Roller", "Drum Seal"],
#     "compressor": ["Compressor"],
#     "capacitor":  ["Capacitor", "Run Capacitor"],
# }

# def build_webcat_candidates(raw_input: str) -> list[str]:
#     """
#     Returns a de-duplicated list of webcat values to try, ordered by specificity:
#     1. The original string (exact)
#     2. Title-cased version
#     3. Any alias expansions of individual tokens
#     """
#     candidates = []
#     seen = set()

#     def add(v):
#         v = v.strip()
#         if v and v not in seen:
#             candidates.append(v)
#             seen.add(v)

#     # Exact input first
#     add(raw_input)
#     add(raw_input.title())

#     # Token-level alias lookup
#     tokens = re.split(r'[\s\-_/|]+', raw_input.lower())
#     for token in tokens:
#         for alias in WEBCAT_ALIASES.get(token, []):
#             add(alias)

#     return candidates


# def search_by_webcat_and_model(webcat_input: str, model_number: str) -> list[dict]:
#     candidates = build_webcat_candidates(webcat_input)
#     print(f"Candidate webcats to try: {candidates}")

#     # ── Tier 1 & 2: filter-based (exact then multi-value OR) ──────────────────
#     # Build an OR filter string across all candidates
#     or_filter = " OR ".join(f'named_tags.webcat:"{c}"' for c in candidates)

#     page = 0
#     results = []

#     while True:
#         response = index.search("", {
#             "filters": or_filter,
#             "hitsPerPage": 100,
#             "page": page,
#         })

#         hits = response.get("hits", [])
#         print(f"[Filter] Page {page} | hits: {len(hits)}")

#         if not hits:
#             break

#         for hit in hits:
#             models_raw = str(
#                 hit.get("meta", {}).get("custom", {}).get("models", "")
#             )
#             if model_number in models_raw:
#                 hit["_matched_via"] = "filter"
#                 results.append(hit)

#         page += 1
#         if page >= response.get("nbPages", 0):
#             break

#     if results:
#         return results

#     # ── Tier 3: keyword search fallback ──────────────────────────────────────
#     print(f"[Fallback] No filter hits — trying keyword search for '{webcat_input}'")
#     page = 0

#     while True:
#         response = index.search(webcat_input, {
#             "hitsPerPage": 100,
#             "page": page,
#         })

#         hits = response.get("hits", [])
#         print(f"[Keyword] Page {page} | hits: {len(hits)}")

#         if not hits:
#             break

#         for hit in hits:
#             models_raw = str(
#                 hit.get("meta", {}).get("custom", {}).get("models", "")
#             )
#             if model_number in models_raw:
#                 hit["_matched_via"] = "keyword_search"
#                 results.append(hit)

#         page += 1
#         if page >= response.get("nbPages", 0):
#             break

#     return results


# # ─────────────────────────────────────────────
# # Run it
# # ─────────────────────────────────────────────
# hits = search_by_webcat_and_model(webcat_input, model_number)

# with open("algolia_results.txt", "w", encoding="utf-8") as f:
#     for hit in hits:
#         f.write(f"Title:   {hit.get('title', '')}\n")
#         f.write(f"SKU:     {hit.get('sku', '')}\n")
#         f.write(f"Webcat:  {hit.get('named_tags', {}).get('webcat', '')}\n")
#         f.write(f"Models:  {hit.get('meta', {}).get('custom', {}).get('models', '')}\n")
#         f.write(f"Via:     {hit.get('_matched_via', '')}\n")
#         f.write("-" * 50 + "\n")

# if hits:
#     print(f"✅ {len(hits)} matching records saved to algolia_results.txt")
# else:
#     print("❌ No matching records found across all tiers.")