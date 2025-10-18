# data_import.py (Enhanced for Resilience)
import os
import requests
import csv
import time
import pandas as pd # Added pandas for final check
from pathlib import Path

# --- CONFIG ---
API_KEY = os.getenv("FDC_API_KEY")
if not API_KEY:
    # Changed error to be less intrusive for environments where API key isn't needed (like offline demo)
    print("⚠️ WARNING: FDC_API_KEY environment variable is not set. Data import will fail if executed.")

OUT_DIR = Path("data")
OUT_DIR.mkdir(exist_ok=True)
OUT_CSV = OUT_DIR / "foods.csv"

NUMERIC_FIELDS = ["calories", "protein", "carbs", "fat", "fiber", "vitamin_c", "iron", "calcium"]
REQUIRED_FIELDS = ["food_id", "name", "category"] + NUMERIC_FIELDS # Added for final validation

NUTRIENT_MAP = {
    "Energy": "calories",
    "Energy (kcal)": "calories",
    "Protein": "protein",
    "Carbohydrate, by difference": "carbs",
    "Total lipid (fat)": "fat",
    "Fiber, total dietary": "fiber",
    "Vitamin C, total ascorbic acid": "vitamin_c",
    "Vitamin C": "vitamin_c",
    "Iron, Fe": "iron",
    "Calcium, Ca": "calcium"
}

SEARCH_QUERIES = [
    "apple", "banana", "rice", "wheat", "oats", "chicken", "eggs", "milk",
    "spinach", "potato", "almonds", "peanut", "tofu", "lentils", "chickpea",
    "salmon", "yogurt", "cheese", "broccoli", "tomato", "onion", "garlic"
]

SEARCH_PAGE_SIZE = 50
MAX_ITEMS = 1200
SLEEP = 0.25


# --- Helper for safe requests with retry ---
def safe_request(method, url, retries=5, backoff=1, **kwargs):
    for attempt in range(retries):
        try:
            r = requests.request(method, url, timeout=60, **kwargs)
            r.raise_for_status()
            return r
        except (requests.ConnectionError, requests.Timeout) as e:
            print(f"⚠️  Connection issue ({e}); retry {attempt + 1}/{retries} ...")
            time.sleep(backoff)
            backoff *= 2
        except requests.HTTPError as e:
            # Handle specific API key errors
            if r and r.status_code in [401, 403]:
                print("❌ HTTP error: Authentication failed. Check your FDC_API_KEY.")
                break
            print(f"❌ HTTP error: {e}")
            break
    print(f"❌ Skipping due to failure: {url}")
    return None


# --- API functions ---
def search_foods(query, pageSize=50):
    if not API_KEY: return []
    print(f"\n🔍 Searching foods for '{query}' ...")
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    r = safe_request("GET", url, params={"api_key": API_KEY, "query": query, "pageSize": pageSize})
    if not r:
        return []
    return r.json().get("foods", [])


def fetch_food(fdc_id):
    if not API_KEY: return None
    url = f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}"
    r = safe_request("GET", url, params={"api_key": API_KEY})
    if not r:
        return None
    return r.json()


def extract_nutrients(item_json):
    out = {k: 0.0 for k in NUMERIC_FIELDS}
    for n in item_json.get("foodNutrients", []):
        name = n.get("nutrientName") or n.get("name")
        val = n.get("value") or n.get("amount") or 0.0
        mapped = NUTRIENT_MAP.get(name)
        if mapped:
            try:
                out[mapped] = float(val)
            except ValueError:
                out[mapped] = 0.0
    return out


# --- Build CSV ---
def build_csv():
    if not API_KEY:
        print("\n🛑 Cannot build CSV: FDC_API_KEY is missing.")
        return

    rows = []
    next_id = 1
    for q in SEARCH_QUERIES:
        foods = search_foods(q, pageSize=SEARCH_PAGE_SIZE)
        if not foods:
            continue

        for f in foods:
            if len(rows) >= MAX_ITEMS:
                break
            fdc = f.get("fdcId")
            detail = fetch_food(fdc)
            if not detail:
                continue

            nutr = extract_nutrients(detail)
            name = detail.get("description") or f.get("description") or "unknown"
            category = detail.get("foodCategory") or detail.get("dataType") or "unknown"
            print(f"✅ Added: {name}")
            row = {"food_id": next_id, "name": name, "category": category, **nutr}
            rows.append(row)
            next_id += 1
            time.sleep(SLEEP)

        if len(rows) >= MAX_ITEMS:
            break

    # Write CSV
    fieldnames = REQUIRED_FIELDS
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Final Check for Resilience (Ensures model.py won't fail due to missing columns)
    try:
        df_check = pd.read_csv(OUT_CSV)
        missing_cols = [col for col in REQUIRED_FIELDS if col not in df_check.columns]
        if missing_cols:
            print(f"\n❌ ERROR: Generated CSV is missing required columns: {missing_cols}")
        else:
            print(f"\n✅ Wrote {len(rows)} rows to {OUT_CSV}. File is complete.")
    except Exception as e:
        print(f"\n❌ ERROR: Failed to read/validate generated CSV: {e}")


# --- Run ---
if __name__ == "__main__":
    build_csv()