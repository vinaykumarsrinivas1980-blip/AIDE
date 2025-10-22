from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class UserProfile:
    calories: float = 2000
    protein: float = 100
    carbs: float = 220
    fat: float = 60
    fiber: float = 30
    vitamin_c: float = 40
    iron: float = 10
    calcium: float = 800
    diet: str = "any"  # any | veg | vegan | non-veg
    allergies: List[str] = None  # e.g., ["nuts", "dairy", "gluten", "egg", "soy"]
    available_items: List[str] = None  # user-available ingredients/foods by name

    def to_target_vector(self) -> Dict[str, float]:
        return {
            "calories": self.calories,
            "protein": self.protein,
            "carbs": self.carbs,
            "fat": self.fat,
            "fiber": self.fiber,
            "vitamin_c": self.vitamin_c,
            "iron": self.iron,
            "calcium": self.calcium,
        }


class IndianMealRecommender:
    def __init__(self, csv_path: str = "data/indian_foods.csv") -> None:
        self.foods = pd.read_csv(csv_path)
        self.numeric_cols = [
            "calories",
            "protein",
            "carbs",
            "fat",
            "fiber",
            "vitamin_c",
            "iron",
            "calcium",
        ]
        # Normalize helper for vector scoring
        self._col_ranges = self._compute_col_ranges()

    def _compute_col_ranges(self) -> Dict[str, float]:
        ranges: Dict[str, float] = {}
        for c in self.numeric_cols:
            col = self.foods[c].astype(float)
            rng = float(col.max() - col.min()) or 1.0
            ranges[c] = rng
        return ranges

    def _filter_df(
        self,
        df: pd.DataFrame,
        diet: str = "any",
        allergies: Optional[List[str]] = None,
        meal_type: Optional[str] = None,
        available_items: Optional[List[str]] = None,
        category: Optional[str] = None,
    ) -> pd.DataFrame:
        out = df
        if diet and diet != "any":
            out = out[out["diet"].str.contains(diet, case=False, na=False)]
        if allergies:
            for a in allergies:
                out = out[~out["allergens"].str.contains(str(a), case=False, na=False)]
        if meal_type:
            out = out[out["meal_type"].str.contains(meal_type, case=False, na=False)]
        if category:
            out = out[out["category"].str.contains(category, case=False, na=False)]
        if available_items:
            names = set([s.strip().lower() for s in available_items if s and str(s).strip()])
            out = out[out["name"].str.lower().isin(names)]
        return out.copy()

    def _score_simple(self, df: pd.DataFrame, target: Dict[str, float]) -> pd.Series:
        if df.empty:
            return pd.Series(dtype=float)
        # Weighted distance prioritizing protein, calories, fiber
        weights = {
            "calories": 0.25,
            "protein": 0.35,
            "carbs": 0.15,
            "fat": 0.10,
            "fiber": 0.10,
            "vitamin_c": 0.025,
            "iron": 0.025,
            "calcium": 0.025,
        }
        diffs = []
        for c in self.numeric_cols:
            t = target.get(c, 0.0)
            v = df[c].astype(float)
            rng = self._col_ranges[c]
            d = (v - t).abs() / rng
            diffs.append(weights.get(c, 0.0) * d)
        total = np.sum(diffs, axis=0)
        return -total  # higher is better

    def recommend_items(
        self,
        profile: UserProfile,
        top_k: int = 6,
        meal_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> pd.DataFrame:
        filtered = self._filter_df(
            self.foods,
            diet=profile.diet,
            allergies=profile.allergies,
            meal_type=meal_type,
            available_items=profile.available_items,
            category=category,
        )
        # Scale targets down to per-item expectations
        target = {k: v / 3.0 for k, v in profile.to_target_vector().items()}  # heuristic
        scores = self._score_simple(filtered, target)
        filtered = filtered.assign(score=scores)
        return filtered.sort_values("score", ascending=False).head(top_k)

    def recommend_meal_combo(
        self,
        profile: UserProfile,
        meal_type: Optional[str] = None,
        max_items: int = 3,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        # Greedy build: pick best item, then update residual target and repeat
        remaining_target = {k: v / 3.0 for k, v in profile.to_target_vector().items()}
        chosen: List[int] = []
        items: List[pd.Series] = []
        for _ in range(max_items):
            df = self._filter_df(
                self.foods,
                diet=profile.diet,
                allergies=profile.allergies,
                meal_type=meal_type,
                available_items=profile.available_items,
            )
            if chosen:
                df = df[~df["food_id"].isin(chosen)]
            score = self._score_simple(df, remaining_target)
            if score.empty:
                break
            best_idx = score.idxmax()
            best = df.loc[best_idx]
            items.append(best)
            chosen.append(int(best["food_id"]))
            # Update residual target
            for c in self.numeric_cols:
                remaining_target[c] = max(0.0, remaining_target[c] - float(best[c]))
        if not items:
            return pd.DataFrame(columns=self.foods.columns.tolist() + ["score"]), {c: 0.0 for c in self.numeric_cols}
        meal_df = pd.DataFrame(items).reset_index(drop=True)
        totals = {c: float(meal_df[c].sum()) for c in self.numeric_cols}
        return meal_df, totals


def parse_user_message(msg: str) -> Dict[str, Optional[str]]:
    """Very simple keyword-based parser for demo purposes."""
    text = (msg or "").lower()
    prefs: Dict[str, Optional[str]] = {
        "diet": None,
        "goal": None,
        "meal_type": None,
        "category": None,
        "available_items": None,
    }
    # Diet
    if any(w in text for w in ["vegan", "plant-based"]):
        prefs["diet"] = "vegan"
    elif any(w in text for w in ["vegetarian", "veg", "paneer-only", "eggless", "jain"]):
        prefs["diet"] = "veg"
    elif "non-veg" in text or "non veg" in text or "chicken" in text or "fish" in text or "egg" in text:
        prefs["diet"] = "non-veg"
    # Meal type
    if "breakfast" in text:
        prefs["meal_type"] = "breakfast"
    elif "lunch" in text:
        prefs["meal_type"] = "lunch"
    elif "dinner" in text:
        prefs["meal_type"] = "dinner"
    # Category
    for cat in ["grain", "legume", "dairy", "protein", "veg", "fruit", "nuts"]:
        if cat in text:
            prefs["category"] = cat
            break
    # Available items: detect pattern "i have ..." or "available: ..."
    for key in ["i have", "available:", "available -", "ingredients:"]:
        if key in text:
            after = text.split(key, 1)[1]
            # split on common separators
            parts = [p.strip() for p in after.replace("and", ",").split(",")]
            prefs["available_items"] = [p for p in parts if p]
            break
    # Goals
    if any(w in text for w in ["weight loss", "fat loss", "diabetes", "diabetic"]):
        prefs["goal"] = "fat_loss" if "weight" in text or "fat" in text else "diabetic"
    elif any(w in text for w in ["muscle", "high protein", "bulk"]):
        prefs["goal"] = "muscle_gain"
    return prefs


def profile_for_goal(goal: Optional[str]) -> UserProfile:
    if goal == "fat_loss":
        return UserProfile(calories=1700, protein=120, carbs=160, fat=55, fiber=35)
    if goal == "muscle_gain":
        return UserProfile(calories=2400, protein=140, carbs=280, fat=70, fiber=30)
    if goal == "diabetic":
        return UserProfile(calories=1900, protein=110, carbs=160, fat=60, fiber=40)
    return UserProfile()
