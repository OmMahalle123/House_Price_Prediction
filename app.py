import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px

st.set_page_config(page_title="House Price AI", layout="wide")

st.title("🏠 AI House Price Prediction System")

data = pd.read_csv("house_data.csv")

try:
    bundle = pickle.load(open("model_bundle.pkl", "rb"))
except:
    st.error("Run train_model.py first")
    st.stop()

lr = bundle["lr"]
rf = bundle["rf"]
metrics = bundle["metrics"]

# Sidebar
st.sidebar.header("Input Features")

area = st.sidebar.slider("Area", 800, 5000, 1500)
bedrooms = st.sidebar.slider("Bedrooms", 1, 10, 3)
age = st.sidebar.slider("Age", 0, 30, 5)
location = st.sidebar.slider("Location Score", 1, 10, 5)

model_choice = st.sidebar.selectbox("Model", ["Random Forest", "Linear Regression"])

if st.sidebar.button("Predict"):
    input_data = np.array([[area, bedrooms, age, location]])
    if model_choice == "Random Forest":
        pred = rf.predict(input_data)[0]
    else:
        pred = lr.predict(input_data)[0]

    st.sidebar.success(f"₹ {int(pred):,}")

# Metrics
st.subheader("Model Performance")
col1, col2 = st.columns(2)
col1.metric("LR R2", f"{metrics['Linear Regression']['R2']:.3f}")
col2.metric("RF R2", f"{metrics['Random Forest']['R2']:.3f}")

# Charts
st.subheader("Area vs Price")
st.plotly_chart(px.scatter(data, x="Area", y="Price", color="Bedrooms"))

st.subheader("Price Distribution")
st.plotly_chart(px.histogram(data, x="Price"))

# Feature Importance
st.subheader("Feature Importance")
importance = rf.feature_importances_
feat_df = pd.DataFrame({
    "Feature": ["Area","Bedrooms","Age","LocationScore"],
    "Importance": importance
})
st.plotly_chart(px.bar(feat_df, x="Feature", y="Importance"))

# Download predictions
st.subheader("Download Predictions")
sample = data[['Area','Bedrooms','Age','LocationScore']]
preds = rf.predict(sample)

out = sample.copy()
out["PredictedPrice"] = preds

st.download_button("Download CSV", out.to_csv(index=False), "predictions.csv")

st.markdown("---")
st.markdown("Final Year ML Project")