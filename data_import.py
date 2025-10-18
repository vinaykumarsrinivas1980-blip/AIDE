"""
data_import.py

Upgraded and hardened data import utility for USDA FDC.
- Adds argparse CLI and structured logging
- Gracefully handles missing optional deps (e.g., pandas)
- Improves HTTP resilience and configurability
"""

from __future__ import annotations

import os
import csv
import time
import logging
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import requests

# --- CONFIG ---
DEFAULT_OUT_DIR = Path("data")
DEFAULT_OUT_DIR.mkdir(exist_ok=True)
DEFAULT_OUT_CSV = DEFAULT_OUT_DIR / "foods.csv"

NUMERIC_FIELDS: List[str] = [
    "calories",
    "protein",
    "carbs",
    "fat",
    "fiber",
    "vitamin_c",
    "iron",
    "calcium",
]
REQUIRED_FIELDS: List[str] = ["food_id", "name", "category", *NUMERIC_FIELDS]

NUTRIENT_MAP: Dict[str, str] = {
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

DEFAULT_SEARCH_QUERIES: List[str] = [
    "apple", "banana", "rice", "wheat", "oats", "chicken", "eggs", "milk",
    "spinach", "potato", "almonds", "peanut", "tofu", "lentils", "chickpea",
    "salmon", "yogurt", "cheese", "broccoli", "tomato", "onion", "garlic"
]

DEFAULT_SEARCH_PAGE_SIZE = 50
DEFAULT_MAX_ITEMS = 1200
DEFAULT_SLEEP_SECONDS = 0.25


@dataclass
class DataImportConfig:
    api_key: Optional[str]
    out_csv: Path
    queries: Sequence[str]
    page_size: int
    max_items: int
    sleep_seconds: float
    log_level: int
    offline: bool
    data_types: Optional[str]
    dedupe_names: bool


# --- Helper for safe requests with retry ---
def safe_request(
    session: requests.Session,
    method: str,
    url: str,
    retries: int = 5,
    backoff_seconds: float = 1.0,
    logger: Optional[logging.Logger] = None,
    **kwargs: Any,
) -> Optional[requests.Response]:
    logger = logger or logging.getLogger(__name__)
    delay = backoff_seconds
    for attempt in range(1, retries + 1):
        try:
            response = session.request(method, url, timeout=60, **kwargs)
            response.raise_for_status()
            return response
        except (requests.ConnectionError, requests.Timeout) as err:
            logger.warning("Connection issue (%s); retry %s/%s in %.1fs", err, attempt, retries, delay)
        except requests.HTTPError as err:
            status = getattr(err.response, "status_code", None)
            if status in (401, 403):
                logger.error("HTTP %s: authentication failed. Check FDC_API_KEY.", status)
                return None
            logger.error("HTTP error: %s", err)
            return None
        except Exception as err:  # Defensive: unexpected
            logger.error("Unexpected error: %s", err)
            return None

        time.sleep(delay)
        delay *= 2

    logger.error("Giving up after %s retries for %s", retries, url)
    return None


# --- API functions ---
def search_foods(
    session: requests.Session,
    api_key: str,
    query: str,
    page_size: int = DEFAULT_SEARCH_PAGE_SIZE,
    data_types: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    logger = logger or logging.getLogger(__name__)
    url = "https://api.nal.usda.gov/fdc/v1/foods/search"
    params: Dict[str, Any] = {"api_key": api_key, "query": query, "pageSize": page_size}
    if data_types:
        params["dataType"] = data_types
    logger.info("Searching: %s", query)
    response = safe_request(session, "GET", url, params=params, logger=logger)
    if not response:
        return []
    data = response.json() or {}
    return list(data.get("foods", []))


def fetch_food(
    session: requests.Session,
    api_key: str,
    fdc_id: int,
    logger: Optional[logging.Logger] = None,
) -> Optional[Dict[str, Any]]:
    logger = logger or logging.getLogger(__name__)
    url = f"https://api.nal.usda.gov/fdc/v1/food/{fdc_id}"
    response = safe_request(session, "GET", url, params={"api_key": api_key}, logger=logger)
    if not response:
        return None
    return response.json()


def extract_nutrients(item_json: Dict[str, Any]) -> Dict[str, float]:
    values: Dict[str, float] = {k: 0.0 for k in NUMERIC_FIELDS}
    for nutrient in item_json.get("foodNutrients", []) or []:
        name = nutrient.get("nutrientName") or nutrient.get("name")
        value = nutrient.get("value") or nutrient.get("amount") or 0.0
        mapped_name = NUTRIENT_MAP.get(str(name))
        if mapped_name is None:
            continue
        try:
            values[mapped_name] = float(value)
        except (TypeError, ValueError):
            values[mapped_name] = 0.0
    return values


def _category_to_str(category: Any) -> str:
    if isinstance(category, dict):
        return (
            category.get("description")
            or category.get("name")
            or str(category)
        )
    return str(category) if category is not None else "unknown"


def build_csv(config: DataImportConfig, logger: Optional[logging.Logger] = None) -> None:
    logger = logger or logging.getLogger(__name__)

    if config.offline:
        logger.info("Running in offline mode; writing sample dataset to %s", config.out_csv)
        rows = _build_offline_sample_rows(config.max_items)
        _write_csv(config.out_csv, rows, logger)
        _final_check(config.out_csv, logger)
        return

    if not config.api_key:
        logger.error("FDC_API_KEY is missing. Provide it or use --offline.")
        return

    rows: List[Dict[str, Any]] = []
    next_id = 1
    names_seen: set[str] = set()

    with requests.Session() as session:
        for query in config.queries:
            foods = search_foods(
                session=session,
                api_key=config.api_key,
                query=query,
                page_size=config.page_size,
                data_types=config.data_types,
                logger=logger,
            )
            if not foods:
                continue

            for f in foods:
                if len(rows) >= config.max_items:
                    break

                fdc_id = f.get("fdcId")
                if fdc_id is None:
                    continue

                detail = fetch_food(session, config.api_key, fdc_id, logger)
                if not detail:
                    continue

                nutrients = extract_nutrients(detail)
                name = (
                    detail.get("description")
                    or f.get("description")
                    or "unknown"
                )
                name = str(name).strip()
                if config.dedupe_names and name in names_seen:
                    continue
                names_seen.add(name)

                category_raw = (
                    detail.get("foodCategory")
                    or detail.get("dataType")
                    or f.get("dataType")
                    or "unknown"
                )
                category = _category_to_str(category_raw)

                logger.debug("Added: %s", name)
                row: Dict[str, Any] = {
                    "food_id": next_id,
                    "name": name,
                    "category": category,
                    **nutrients,
                }
                rows.append(row)
                next_id += 1
                time.sleep(config.sleep_seconds)

            if len(rows) >= config.max_items:
                break

    _write_csv(config.out_csv, rows, logger)
    _final_check(config.out_csv, logger)


def _write_csv(out_csv: Path, rows: Sequence[Dict[str, Any]], logger: Optional[logging.Logger] = None) -> None:
    logger = logger or logging.getLogger(__name__)
    fieldnames = REQUIRED_FIELDS
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            safe_row = {**{k: 0.0 for k in NUMERIC_FIELDS}, **row}
            for k in NUMERIC_FIELDS:
                try:
                    safe_row[k] = float(safe_row.get(k, 0.0) or 0.0)
                except (TypeError, ValueError):
                    safe_row[k] = 0.0
            writer.writerow(safe_row)
    logger.info("Wrote %s rows to %s", len(rows), out_csv)


def _final_check(out_csv: Path, logger: Optional[logging.Logger] = None) -> None:
    logger = logger or logging.getLogger(__name__)
    # Prefer pandas if available; otherwise do a lightweight CSV validation
    try:
        import pandas as pd  # type: ignore

        df = pd.read_csv(out_csv)
        missing_cols = [c for c in REQUIRED_FIELDS if c not in df.columns]
        if missing_cols:
            logger.error("Generated CSV missing required columns: %s", missing_cols)
        else:
            logger.info("CSV validation passed with %s columns.", len(df.columns))
    except Exception as err:
        # Fallback: minimal validation without pandas
        try:
            with open(out_csv, newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                header = reader.fieldnames or []
                missing_cols = [c for c in REQUIRED_FIELDS if c not in header]
                if missing_cols:
                    logger.error("Generated CSV missing required columns: %s", missing_cols)
                else:
                    logger.info("CSV validation (fallback) passed.")
        except Exception as nested_err:
            logger.error("Failed to read/validate generated CSV: %s (original: %s)", nested_err, err)


def _build_offline_sample_rows(limit: int) -> List[Dict[str, Any]]:
    sample: List[Dict[str, Any]] = [
        {"name": "Apple", "category": "Fruit", "calories": 52, "protein": 0.3, "carbs": 14, "fat": 0.2, "fiber": 2.4, "vitamin_c": 4.6, "iron": 0.1, "calcium": 6},
        {"name": "Banana", "category": "Fruit", "calories": 96, "protein": 1.3, "carbs": 27, "fat": 0.3, "fiber": 2.6, "vitamin_c": 8.7, "iron": 0.3, "calcium": 5},
        {"name": "Chicken Breast", "category": "Poultry", "calories": 165, "protein": 31, "carbs": 0, "fat": 3.6, "fiber": 0, "vitamin_c": 0, "iron": 0.9, "calcium": 11},
        {"name": "Broccoli", "category": "Vegetable", "calories": 34, "protein": 2.8, "carbs": 7, "fat": 0.4, "fiber": 2.6, "vitamin_c": 89.2, "iron": 0.7, "calcium": 47},
        {"name": "Tofu", "category": "Soy", "calories": 76, "protein": 8, "carbs": 1.9, "fat": 4.8, "fiber": 0.3, "vitamin_c": 0.1, "iron": 1.6, "calcium": 350},
    ]
    rows: List[Dict[str, Any]] = []
    for idx, item in enumerate(sample, start=1):
        if len(rows) >= limit:
            break
        row = {"food_id": idx, **{k: 0.0 for k in NUMERIC_FIELDS}, **item}
        rows.append(row)
    return rows


def _configure_logging(level: int) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    return logging.getLogger("data_import")


def _parse_args(argv: Optional[Sequence[str]] = None) -> DataImportConfig:
    parser = argparse.ArgumentParser(description="Import nutrition data from USDA FDC API")
    parser.add_argument("--out", dest="out", type=Path, default=DEFAULT_OUT_CSV, help="Output CSV path")
    parser.add_argument("-q", "--query", dest="queries", action="append", default=None, help="Search query; can be repeated")
    parser.add_argument("--page-size", dest="page_size", type=int, default=DEFAULT_SEARCH_PAGE_SIZE)
    parser.add_argument("--max-items", dest="max_items", type=int, default=DEFAULT_MAX_ITEMS)
    parser.add_argument("--sleep", dest="sleep_seconds", type=float, default=DEFAULT_SLEEP_SECONDS, help="Sleep seconds between item fetches")
    parser.add_argument("--log-level", dest="log_level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"])
    parser.add_argument("--offline", dest="offline", action="store_true", help="Generate a small offline sample instead of calling the API")
    parser.add_argument("--data-types", dest="data_types", default=None, help="Comma-separated FDC data types to filter (e.g. 'Foundation,SR Legacy')")
    parser.add_argument("--no-dedupe", dest="dedupe_names", action="store_false", help="Do not deduplicate by food name")

    args = parser.parse_args(argv)

    api_key = os.getenv("FDC_API_KEY")
    queries = args.queries if args.queries else DEFAULT_SEARCH_QUERIES
    out_csv: Path = args.out
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    config = DataImportConfig(
        api_key=api_key,
        out_csv=out_csv,
        queries=queries,
        page_size=args.page_size,
        max_items=args.max_items,
        sleep_seconds=args.sleep_seconds,
        log_level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        offline=bool(args.offline),
        data_types=args.data_types,
        dedupe_names=bool(args.dedupe_names),
    )
    return config


def main(argv: Optional[Sequence[str]] = None) -> None:
    config = _parse_args(argv)
    logger = _configure_logging(config.log_level)

    if not config.api_key and not config.offline:
        logger.warning("FDC_API_KEY not set. Use --offline to generate a sample dataset.")

    build_csv(config, logger)


# --- Run ---
if __name__ == "__main__":
    main()