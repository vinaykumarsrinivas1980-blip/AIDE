# app.py (Fixed Logic and UI Cleanup)
import json
from pathlib import Path

import pandas as pd
import streamlit as st

# Your project imports
from database import init_db, SessionLocal, add_user, get_user, save_feedback, User # Import User for type hint/check
from model import MealRecommender, default_profile_for_goal
from recipes import build_recipe # Keep import for recipe builder

# ----------------------------
# Page setup
# ----------------------------
st.set_page_config(page_title="AI Meal Recommender", layout="wide")
st.title("AI-based Healthy Meal Recommender (Local)")

# ----------------------------
# Initialize heavy resources once
# ----------------------------
@st.cache_resource
def _init_db_once():
    init_db()
    return True

@st.cache_resource
def _get_recommender():
    # Build/Load the recommender and any backing data only once
    return MealRecommender()

_init_db_once()
reco = _get_recommender()  # cached resource

# ----------------------------
# Sidebar: Create profile
# ----------------------------
st.sidebar.header("Create Profile")
name = st.sidebar.text_input("Name", value="Guest", key="name")
age = st.sidebar.number_input("Age", min_value=10, max_value=100, value=25, key="age")
sex = st.sidebar.selectbox("Sex", ["Male", "Female", "Other"], key="sex")
height = st.sidebar.number_input("Height (cm)", min_value=100, max_value=230, value=170, key="height")
weight = st.sidebar.number_input("Weight (kg)", min_value=30, max_value=200, value=70, key="weight")
goal = st.sidebar.selectbox("Goal", ["maintenance", "fat_loss", "muscle_gain", "diabetic"], key="goal")
activity = st.sidebar.selectbox("Activity level", ["low", "moderate", "high"], key="activity")

if st.sidebar.button("Create Profile (save)", key="create_profile"):
    session = SessionLocal()
    try:
        profile_obj = default_profile_for_goal(goal)
        uid = add_user(
            session,
            name,
            age,
            sex,
            height,
            weight,
            goal,
            activity,
            json.dumps(profile_obj), # Save default vector initially
        )
        st.sidebar.success(f"Saved profile. Your user id: {uid}")
    finally:
        session.close()

# ----------------------------
# Load or default profile
# ----------------------------
st.header("Use your profile")
# NOTE: Setting the initial value to None/0 helps distinguish between no input and user ID 0
uid_input = st.number_input("Enter user id (if saved):", min_value=0, value=0, key="uid_input")

current_user = None
if uid_input > 0:
    session = SessionLocal()
    try:
        # Load user and close session quickly
        current_user = get_user(session, uid_input)
    finally:
        session.close()

    if current_user:
        st.info(f"Loaded user {current_user.name} — goal: {current_user.goal}")
        try:
            # Load the current *personalized* profile vector
            profile = json.loads(current_user.pref_vector) if getattr(current_user, "pref_vector", None) else default_profile_for_goal(current_user.goal)
        except Exception:
            # Fallback to default if pref_vector is corrupt
            profile = default_profile_for_goal(current_user.goal)
    else:
        st.warning("User not found. Using default profile.")
        profile = default_profile_for_goal(goal)
else:
    # Use sidebar goal as fallback for anonymous users
    profile = default_profile_for_goal(goal)

# ----------------------------
# Nutrient targets (editable)
# ----------------------------
st.subheader("Nutrient targets (editable)")
# Use the loaded/updated 'profile' dictionary as initial values
cols = st.columns(4)
with cols[0]:
    cal = st.number_input("Calories", value=int(profile.get("calories", 2000)), key="cal")
    protein = st.number_input("Protein (g)", value=int(profile.get("protein", 120)), key="protein")
with cols[1]:
    carbs = st.number_input("Carbs (g)", value=int(profile.get("carbs", 240)), key="carbs")
    fat = st.number_input("Fat (g)", value=int(profile.get("fat", 60)), key="fat")
with cols[2]:
    fiber = st.number_input("Fiber (g)", value=int(profile.get("fiber", 25)), key="fiber")
    vitc = st.number_input("Vitamin C (mg)", value=int(profile.get("vitamin_c", 30)), key="vitc")
with cols[3]:
    iron = st.number_input("Iron (mg)", value=int(profile.get("iron", 9)), key="iron")
    calcium = st.number_input("Calcium (mg)", value=int(profile.get("calcium", 700)), key="calcium")

profile_input = {
    "calories": float(cal),
    "protein": float(protein),
    "carbs": float(carbs),
    "fat": float(fat),
    "fiber": float(fiber),
    "vitamin_c": float(vitc),
    "iron": float(iron),
    "calcium": float(calcium),
}

# ----------------------------
# Recommendations (cache pure data)
# ----------------------------
@st.cache_data(show_spinner=False)
def _recommend_for_profile_cached(profile_input, top_k, category):
    # This now calls the fixed method in model.py
    return reco.recommend_for_profile(profile_input, top_k=top_k, category=category)

st.subheader("Get Recommendations")
cat = st.selectbox("Category (optional)", ["", "protein", "fruit", "veg", "grain", "dairy", "nuts"], key="cat")
top_k = st.slider("Number of results", 3, 12, 6, key="topk")

if st.button("Recommend", key="recommend_btn"):
    # Clear data cache whenever the recommend button is pressed to ensure fresh data.
    _recommend_for_profile_cached.clear() 
    
    df = _recommend_for_profile_cached(profile_input, top_k, (cat if cat != "" else None))
    
    # Bug Fix: Handle empty recommendation result
    if df.empty:
        st.warning("No foods matched the filtered criteria. Try selecting a different category or adjusting targets.")
    else:
        st.dataframe(df)

        st.write("Rate items to save feedback (1=dislike ... 5=love).")
        for _, r in df.iterrows():
            c1, c2, c3 = st.columns([4, 1, 1])
            with c1:
                st.write(f"**{r['name']}** — {int(r['calories'])} kcal")
            with c2:
                # Set default rating to neutral (3)
                rating = st.radio(
                    "Rate",
                    options=[1, 2, 3, 4, 5],
                    index=2, 
                    key=f"rate_{int(r['food_id'])}",
                )
            with c3:
                if st.button("Save", key=f"save_{int(r['food_id'])}"):
                    if uid_input > 0:
                        session = SessionLocal()
                        try:
                            save_feedback(session, int(uid_input), int(r["food_id"]), int(rating))
                            st.success(f"Saved rating {rating} for {r['name']}. Apply feedback below!")
                        finally:
                            session.close()
                    else:
                        st.warning("Save a profile first and enter its user id to store feedback.")

# ----------------------------
# Apply feedback updates (Personalization)
# ----------------------------
st.markdown("---")
st.header("Apply stored feedback to profile (Personalization)")

if st.button("Apply feedback updates (for entered user id)", key="apply_updates"):
    if uid_input <= 0:
        st.warning("Enter a valid user id.")
    else:
        # Clear recommendation cache so the next run uses the new profile
        _recommend_for_profile_cached.clear()
        
        ok = reco.apply_feedback_updates_for_user(int(uid_input))
        
        if ok:
            st.success("Applied feedback! The profile targets above (calories, protein, etc.) are now updated. Rerun the 'Recommend' button to see personalized results.")
            # Trick to force Streamlit to refresh the input fields with new values from 'profile'
            st.session_state.uid_input = 0 # Temporarily reset to trigger reload logic
            st.experimental_rerun()
        else:
            st.info("No new, meaningful feedback found or user missing.")

# ----------------------------
# Recipe Builder (Cleanup and display fix)
# ----------------------------
st.markdown("---")
st.header("Recipe Builder")

names = list(reco.foods["name"].astype(str).values)
sel = st.multiselect("Pick foods to add (search by name)", names, max_selections=12, key="recipe_sel")

items = []
if sel:
    for s in sel:
        row = reco.foods[reco.foods["name"] == s].iloc[0]
        qty = st.number_input(
            f"Servings for {s}",
            min_value=0.0,
            value=1.0,
            key=f"qty_{int(row['food_id'])}",
        )
        items.append((int(row["food_id"]), float(qty)))

    if st.button("Build recipe", key="build_recipe_btn"):
        recipe = build_recipe("custom recipe", items)
        st.write("Recipe totals:")
        st.json(recipe["totals"])
        st.write("Items:")
        # Fix: Use pandas table and set food_id as index for clean display
        st.table(pd.DataFrame(recipe["items"]).set_index('food_id')) 

# ----------------------------
# Bulk CSV match (No change needed)
# ----------------------------
st.markdown("---")
st.header("Bulk: Upload foods CSV to match (optional)")

uploaded = st.file_uploader("Upload CSV with column 'name' or 'food_id'", type="csv", key="uploader")

if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded)
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")
        df_in = None

    if df_in is not None:
        out = []
        lower_cols = {c.lower(): c for c in df_in.columns}
        has_id = "food_id" in lower_cols
        has_name = "name" in lower_cols

        for _, row in df_in.iterrows():
            if has_id and (not pd.isna(row.get(lower_cols["food_id"], None))):
                try:
                    fid = int(row[lower_cols["food_id"]])
                    f = reco.get_food_by_id(fid)
                    if f:
                        out.append(f)
                except Exception:
                    pass
            elif has_name and (not pd.isna(row.get(lower_cols["name"], None))):
                q = str(row[lower_cols["name"]])
                match = reco.foods[reco.foods["name"].str.contains(q, case=False, na=False)]
                if not match.empty:
                    out.append(match.iloc[0].to_dict())

        if out:
            st.write("Matched Foods:")
            st.dataframe(pd.DataFrame(out).set_index('food_id'))
        else:
            st.write("No matches found in the uploaded CSV.")