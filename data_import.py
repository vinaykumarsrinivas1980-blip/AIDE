# data_import.py (Upgraded: retries, CLI, offline fallback, dedupe, units)
import os
import csv
import time
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import pandas as pd

# --- CONFIG (defaults; can be overridden by CLI) ---
API_KEY = os.getenv("FDC_API_KEY")

DEFAULT_OUT_DIR = Path("data")
DEFAULT_OUT_DIR.mkdir(exist_ok=True)
DEFAULT_OUT_CSV = DEFAULT_OUT_DIR / "foods.csv"

NUMERIC_FIELDS = [
    "calories",
    "protein",
    "carbs",
    "fat",
    "fiber",
    "vitamin_c",
    "iron",
    "calcium",
]
REQUIRED_FIELDS = ["food_id", "name", "category"] + NUMERIC_FIELDS

NUTRIENT_MAP = {
    # Energy
    "Energy": "calories",
    "Energy (kcal)": "calories",
    "Energy (Atwater General Factors)": "calories",
    # Macronutrients
    "Protein": "protein",
    "Carbohydrate, by difference": "carbs",
    "Total lipid (fat)": "fat",
    # Fiber
    "Fiber, total dietary": "fiber",
    # Vitamins & minerals
    "Vitamin C, total ascorbic acid": "vitamin_c",
    "Vitamin C": "vitamin_c",
    "Iron, Fe": "iron",
    "Calcium, Ca": "calcium",
}

SEARCH_QUERIES = [
    "apple", "banana", "rice", "wheat", "oats", "chicken", "eggs", "milk",
    "spinach", "potato", "almonds", "peanut", "tofu", "lentils", "chickpea",
    "salmon", "yogurt", "cheese", "broccoli", "tomato", "onion", "garlic"
]

SEARCH_PAGE_SIZE = 50
MAX_ITEMS = 1200
SLEEP = 0.25


# --- HTTP session with robust retry/backoff ---
def _create_session() -> requests.Session:
    session = requests.Session()
    # Retry on common transient errors, including rate limit 429
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({
        "Accept": "application/json",
        "User-Agent": "data-import-script/1.0 (+https://github.com/)",
    })
    return session


SESSION = _create_session()


# --- Helper for safe requests with retry ---
def safe_request(method: str, url: str, **kwargs) -> Optional[requests.Response]:
    try:
        response = SESSION.request(method, url, timeout=60, **kwargs)
        # Handle explicit auth failures clearly
        if response.status_code in (401, 403):
            print("❌ Authentication failed. Check FDC_API_KEY.")
            return None
        response.raise_for_status()
        return response
    except (requests.ConnectionError, requests.Timeout) as exc:
        print(f"⚠️ Connection issue: {exc}")
    except requests.HTTPError as exc:
        print(f"❌ HTTP error: {exc}")
    except Exception as exc:
        print(f"❌ Unexpected error: {exc}")
    print(f"❌ Skipping due to failure: {url}")
    return None


# --- API functions ---
def search_foods(query: str, page_size: int = 50, api_key: Optional[str] = None) -> List[Dict]:
    effective_key = api_key or API_KEY
    if not effective_key:
        return []
    print(f"\n🔍 Searching foods for '{query}' ...")
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    resp = safe_request(
        "GET",
        url,
        params={
            "api_key": effective_key,
            "query": query,
            "pageSize": page_size,
        },
    )
    if not resp:
        return []
    return resp.json().get("foods", [])


def fetch_food(fdc_id: int, api_key: Optional[str] = None) -> Optional[Dict]:
    effective_key = api_key or API_KEY
    if not effective_key:
        return None
    url = f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}"
    resp = safe_request("GET", url, params={"api_key": effective_key})
    if not resp:
        return None
    return resp.json()


def _kj_to_kcal(kj: float) -> float:
    return float(kj) * 0.239005736


def extract_nutrients(item_json: Dict) -> Dict[str, float]:
    values: Dict[str, float] = {k: 0.0 for k in NUMERIC_FIELDS}
    for entry in item_json.get("foodNutrients", []):
        # FDC sometimes nests nutrient details under 'nutrient'
        nutrient_obj = entry.get("nutrient") or {}
        name = (
            entry.get("nutrientName")
            or entry.get("name")
            or nutrient_obj.get("name")
        )
        if not name:
            continue
        unit = (
            entry.get("unitName")
            or nutrient_obj.get("unitName")
            or ""
        )
        raw_val = entry.get("value")
        if raw_val is None:
            raw_val = entry.get("amount", 0.0)

        mapped = NUTRIENT_MAP.get(name)
        if not mapped:
            continue

        try:
            numeric_val = float(raw_val) if raw_val is not None else 0.0
        except (TypeError, ValueError):
            numeric_val = 0.0

        # Normalize units: Energy may be reported in kJ; convert to kcal
        if mapped == "calories" and unit.upper() == "KJ":
            numeric_val = _kj_to_kcal(numeric_val)

        values[mapped] = numeric_val
    return values


def simplify_category(category: Optional[str]) -> str:
    if not category:
        return "unknown"
    c = str(category).lower()
    if any(k in c for k in ("beef", "pork", "chicken", "turkey", "fish", "meat", "egg")):
        return "protein"
    if any(k in c for k in ("fruit",)):
        return "fruit"
    if any(k in c for k in ("vegetable", "veg", "greens", "leaf")):
        return "veg"
    if any(k in c for k in ("grain", "cereal", "rice", "wheat", "oat", "bread", "pasta")):
        return "grain"
    if any(k in c for k in ("dairy", "milk", "cheese", "yogurt")):
        return "dairy"
    if any(k in c for k in ("nut", "almond", "peanut", "walnut", "cashew")):
        return "nuts"
    return c


def write_csv(rows: List[Dict], out_csv: Path) -> None:
    fieldnames = REQUIRED_FIELDS
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_csv(out_csv: Path) -> None:
    try:
        df_check = pd.read_csv(out_csv)
        missing_cols = [col for col in REQUIRED_FIELDS if col not in df_check.columns]
        if missing_cols:
            print(f"\n❌ ERROR: Generated CSV is missing required columns: {missing_cols}")
        else:
            print(f"\n✅ Validation OK. {len(df_check)} rows in {out_csv}")
    except Exception as exc:
        print(f"\n❌ ERROR: Failed to read/validate generated CSV: {exc}")


def build_csv(
    out_csv: Path = DEFAULT_OUT_CSV,
    max_items: int = MAX_ITEMS,
    queries: Optional[List[str]] = None,
    page_size: int = SEARCH_PAGE_SIZE,
    sleep_seconds: float = SLEEP,
    api_key: Optional[str] = None,
) -> None:
    effective_key = api_key or API_KEY
    if not effective_key:
        print("\n🛑 Cannot build CSV from API: FDC_API_KEY is missing.")
        return

    search_terms = queries or SEARCH_QUERIES
    rows: List[Dict] = []
    seen_fdc_ids = set()
    next_food_id = 1

    for query in search_terms:
        foods = search_foods(query, page_size=page_size, api_key=effective_key)
        if not foods:
            continue

        for food in foods:
            if len(rows) >= max_items:
                break
            fdc_id = food.get("fdcId")
            if not fdc_id or fdc_id in seen_fdc_ids:
                continue

            detail = fetch_food(fdc_id, api_key=effective_key)
            if not detail:
                continue

            nutrients = extract_nutrients(detail)
            name = (
                detail.get("description")
                or food.get("description")
                or "unknown"
            )
            category_raw = (
                detail.get("foodCategory")
                or detail.get("dataType")
                or food.get("dataType")
                or "unknown"
            )
            category = simplify_category(category_raw)

            rows.append({
                "food_id": next_food_id,
                "name": str(name),
                "category": category,
                **nutrients,
            })
            seen_fdc_ids.add(fdc_id)
            next_food_id += 1
            print(f"✅ Added: {name}")
            time.sleep(sleep_seconds)

        if len(rows) >= max_items:
            break

    write_csv(rows, out_csv)
    validate_csv(out_csv)


def build_offline_csv(out_csv: Path) -> None:
    # Minimal offline sample to allow the app to run without API access
    sample_rows = [
        {"food_id": 1, "name": "Apple", "category": "fruit", "calories": 52, "protein": 0.3, "carbs": 14, "fat": 0.2, "fiber": 2.4, "vitamin_c": 4.6, "iron": 0.1, "calcium": 6},
        {"food_id": 2, "name": "Banana", "category": "fruit", "calories": 96, "protein": 1.3, "carbs": 27, "fat": 0.3, "fiber": 2.6, "vitamin_c": 8.7, "iron": 0.3, "calcium": 5},
        {"food_id": 3, "name": "Chicken breast", "category": "protein", "calories": 165, "protein": 31, "carbs": 0, "fat": 3.6, "fiber": 0, "vitamin_c": 0, "iron": 0.9, "calcium": 15},
        {"food_id": 4, "name": "Oats", "category": "grain", "calories": 389, "protein": 16.9, "carbs": 66.3, "fat": 6.9, "fiber": 10.6, "vitamin_c": 0, "iron": 4.7, "calcium": 54},
        {"food_id": 5, "name": "Whole milk", "category": "dairy", "calories": 61, "protein": 3.2, "carbs": 4.8, "fat": 3.3, "fiber": 0, "vitamin_c": 0, "iron": 0, "calcium": 113},
        {"food_id": 6, "name": "Almonds", "category": "nuts", "calories": 579, "protein": 21.2, "carbs": 21.6, "fat": 49.9, "fiber": 12.5, "vitamin_c": 0, "iron": 3.7, "calcium": 269},
        {"food_id": 7, "name": "Broccoli", "category": "veg", "calories": 34, "protein": 2.8, "carbs": 6.6, "fat": 0.4, "fiber": 2.6, "vitamin_c": 89.2, "iron": 0.7, "calcium": 47},
        {"food_id": 8, "name": "Tofu", "category": "protein", "calories": 76, "protein": 8, "carbs": 1.9, "fat": 4.8, "fiber": 0.3, "vitamin_c": 0.1, "iron": 1.6, "calcium": 350},
        {"food_id": 9, "name": "Salmon", "category": "protein", "calories": 208, "protein": 20, "carbs": 0, "fat": 13, "fiber": 0, "vitamin_c": 0, "iron": 0.3, "calcium": 9},
        {"food_id": 10, "name": "Yogurt", "category": "dairy", "calories": 59, "protein": 10, "carbs": 3.6, "fat": 0.4, "fiber": 0, "vitamin_c": 0.5, "iron": 0.1, "calcium": 110},
        {"food_id": 11, "name": "Lentils", "category": "protein", "calories": 352, "protein": 24.6, "carbs": 63.4, "fat": 1.1, "fiber": 10.7, "vitamin_c": 4.5, "iron": 6.5, "calcium": 35},
        {"food_id": 12, "name": "Cheddar cheese", "category": "dairy", "calories": 402, "protein": 25, "carbs": 1.3, "fat": 33, "fiber": 0, "vitamin_c": 0, "iron": 0.7, "calcium": 721},
    ]

    # Ensure all required fields are present
    for row in sample_rows:
        for key in REQUIRED_FIELDS:
            if key not in row:
                if key == "name":
                    row[key] = "unknown"
                elif key == "category":
                    row[key] = "unknown"
                elif key == "food_id":
                    row[key] = 0
                else:
                    row[key] = 0.0

    write_csv(sample_rows, out_csv)
    validate_csv(out_csv)


# --- CLI ---
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import foods from FDC API into CSV")
    parser.add_argument("--out", type=str, default=str(DEFAULT_OUT_CSV), help="Output CSV path")
    parser.add_argument("--max-items", type=int, default=MAX_ITEMS, help="Max number of foods to fetch")
    parser.add_argument("--page-size", type=int, default=SEARCH_PAGE_SIZE, help="Search page size")
    parser.add_argument("--sleep", type=float, default=SLEEP, help="Sleep between item requests (seconds)")
    parser.add_argument(
        "--queries",
        type=str,
        default=",".join(SEARCH_QUERIES),
        help="Comma-separated search queries",
    )
    parser.add_argument("--api-key", type=str, default=os.getenv("FDC_API_KEY", ""), help="FDC API key (overrides env)")
    parser.add_argument("--offline", action="store_true", help="Generate offline sample CSV instead of calling API")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_csv = Path(args.out)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    effective_key = (args.api_key or "").strip() or API_KEY

    if args.offline or not effective_key:
        if not effective_key and not args.offline:
            print("⚠️ FDC_API_KEY missing — generating offline sample instead.")
        build_offline_csv(out_csv)
        return

    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    build_csv(
        out_csv=out_csv,
        max_items=args.max_items,
        queries=queries,
        page_size=args.page_size,
        sleep_seconds=args.sleep,
        api_key=effective_key,
    )


# --- Run ---
if __name__ == "__main__":
    main()