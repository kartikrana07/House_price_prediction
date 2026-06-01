import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns

# ─── Page Config ───────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ─── Load & Train Model (cached so it runs only once) ──────
@st.cache_resource
def load_model():
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return model, df, r2, mae

model, df, r2, mae = load_model()

# ─── Header ────────────────────────────────────────────────
st.title("🏠 House Price Prediction App")
st.markdown("Predict California house prices using a **Random Forest** model trained on the California Housing Dataset.")
st.divider()

# ─── Layout: Two Columns ───────────────────────────────────
col1, col2 = st.columns([1, 1])

# ─── LEFT: Input Form ──────────────────────────────────────
with col1:
    st.subheader("📋 Enter House Details")

    med_inc = st.slider(
        "Median Income (in $10,000s)",
        min_value=0.5, max_value=15.0, value=5.0, step=0.1,
        help="Median income of households in the block"
    )
    house_age = st.slider(
        "House Age (years)",
        min_value=1, max_value=52, value=20,
        help="Median age of houses in the block"
    )
    avg_rooms = st.slider(
        "Average Rooms per House",
        min_value=1.0, max_value=15.0, value=5.0, step=0.1
    )
    avg_bedrooms = st.slider(
        "Average Bedrooms per House",
        min_value=0.5, max_value=5.0, value=1.0, step=0.1
    )
    population = st.number_input(
        "Block Population",
        min_value=1, max_value=40000, value=1500
    )
    avg_occupancy = st.slider(
        "Average Occupancy (persons per house)",
        min_value=1.0, max_value=20.0, value=3.0, step=0.1
    )
    latitude = st.number_input(
        "Latitude", min_value=32.0, max_value=42.0, value=37.5, step=0.01
    )
    longitude = st.number_input(
        "Longitude", min_value=-125.0, max_value=-114.0, value=-122.0, step=0.01
    )

    predict_btn = st.button("🔍 Predict Price", use_container_width=True, type="primary")

# ─── RIGHT: Prediction Result + Model Info ─────────────────
with col2:
    st.subheader("📊 Prediction Result")

    if predict_btn:
        input_data = np.array([[
            med_inc, house_age, avg_rooms, avg_bedrooms,
            population, avg_occupancy, latitude, longitude
        ]])

        prediction = model.predict(input_data)[0]
        price_usd = prediction * 100000  # Dataset values are in $100,000 units

        st.success(f"### Estimated House Price")
        st.metric(
            label="Predicted Price",
            value=f"${price_usd:,.0f}",
            delta=f"~${price_usd * 0.05:,.0f} margin of error"
        )

        st.info(
            f"💡 The model predicts a median house value of "
            f"**${price_usd:,.0f}** for a block with these characteristics."
        )
    else:
        st.info("👈 Fill in the house details on the left and click **Predict Price**.")

    st.divider()

    # Model Performance Metrics
    st.subheader("🤖 Model Performance")
    m1, m2 = st.columns(2)
    m1.metric("R² Score", f"{r2:.4f}", help="Closer to 1.0 is better")
    m2.metric("MAE", f"${mae * 100000:,.0f}", help="Mean Absolute Error in dollars")

# ─── Bottom Section: EDA Charts ────────────────────────────
st.divider()
st.subheader("📈 Data Insights")

tab1, tab2, tab3 = st.tabs(["Target Distribution", "Correlation Heatmap", "Feature Importance"])

with tab1:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df['MedHouseVal'], bins=50, kde=True, ax=ax, color='steelblue')
    ax.set_title("Distribution of House Prices")
    ax.set_xlabel("Median House Value (in $100,000s)")
    st.pyplot(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    st.pyplot(fig)

with tab3:
    feature_names = df.drop('MedHouseVal', axis=1).columns
    importances = model.feature_importances_
    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_df = feat_df.sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(feat_df['Feature'], feat_df['Importance'], color='steelblue')
    ax.set_title("Random Forest Feature Importances")
    ax.set_xlabel("Importance Score")
    st.pyplot(fig)