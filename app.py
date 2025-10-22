import streamlit as st
import pandas as pd
from typing import List, Optional

from recommender import IndianMealRecommender, UserProfile, parse_user_message, profile_for_goal

st.set_page_config(page_title="Indian Healthy Meal Chatbot", layout="wide")

@st.cache_resource
def _get_recommender():
    return IndianMealRecommender("data/indian_foods.csv")

reco = _get_recommender()

st.title("Indian Healthy Meal Recommendation Chatbot")
st.caption("Type your preferences, goals, and available items. Example: 'I'm vegetarian, need high protein dinner. I have paneer, spinach and roti'.")

with st.sidebar:
    st.header("Preferences")
    diet = st.selectbox("Diet", ["any", "veg", "vegan", "non-veg"], index=0)
    allergies = st.multiselect("Allergies", ["nuts", "dairy", "gluten", "egg", "soy"], [])
    goal = st.selectbox("Goal", ["maintenance", "fat_loss", "muscle_gain", "diabetic"], index=0)
    meal_type = st.selectbox("Meal type", ["any", "breakfast", "lunch", "dinner"], index=0)
    available_text = st.text_area("Available items (comma separated names)")

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Tell me your diet, goal, meal type, and what you have. I'll suggest Indian meals."}
    ]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask for a meal suggestion...")


def build_profile(diet: str, goal: str, allergies: List[str], available_text: str) -> UserProfile:
    base = profile_for_goal(None if goal == "maintenance" else goal)
    base.diet = diet
    base.allergies = allergies or []
    if available_text:
        base.available_items = [s.strip() for s in available_text.split(",") if s.strip()]
    else:
        base.available_items = None
    return base


if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Merge parsed prefs from the free text with sidebar defaults
    parsed = parse_user_message(prompt)
    eff_diet = parsed["diet"] or diet
    eff_goal = parsed["goal"] or (None if goal == "maintenance" else goal)
    eff_meal_type = parsed["meal_type"] or (None if meal_type == "any" else meal_type)
    eff_available = parsed["available_items"] or ([s.strip() for s in available_text.split(",") if s.strip()] if available_text else None)

    profile = profile_for_goal(eff_goal)
    profile.diet = eff_diet or "any"
    profile.allergies = allergies
    profile.available_items = eff_available

    top_items = reco.recommend_items(profile, top_k=6, meal_type=eff_meal_type)
    meal_df, totals = reco.recommend_meal_combo(profile, meal_type=eff_meal_type)

    def fmt_item_row(row) -> str:
        return f"- {row['name']} — {int(row['calories'])} kcal, P{int(row['protein'])}/C{int(row['carbs'])}/F{int(row['fat'])}"

    if top_items.empty and meal_df.empty:
        reply = "I couldn't find matching foods. Try relaxing filters or adding more available items."
    else:
        lines: List[str] = []
        if not meal_df.empty:
            lines.append("Here is a simple meal combo:")
            for _, r in meal_df.iterrows():
                lines.append(fmt_item_row(r))
            lines.append(
                f"Total approx: {int(totals['calories'])} kcal, P{int(totals['protein'])}/C{int(totals['carbs'])}/F{int(totals['fat'])}, fiber {int(totals['fiber'])}g"
            )
        if not top_items.empty:
            lines.append("")
            lines.append("Other good options:")
            for _, r in top_items.iterrows():
                lines.append(fmt_item_row(r))
        reply = "\n".join(lines)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
