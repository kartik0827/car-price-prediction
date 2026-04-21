import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.linear_model import LinearRegression, Lasso

# Set page config
st.set_page_config(page_title="Car Price Prediction", layout="wide")

# Custom styling
st.markdown("""
    <style>
    .header {
        text-align: center;
        padding: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚗 Car Price Prediction")
st.markdown("---")

# Load models
@st.cache_resource
def load_models():
    with open('models/linear_regression_model.pkl', 'rb') as f:
        lin_reg = pickle.load(f)
    with open('models/lasso_model.pkl', 'rb') as f:
        lasso = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        features = pickle.load(f)
    return lin_reg, lasso, features

try:
    lin_reg_model, lasso_model, feature_names = load_models()
    models_loaded = True
except FileNotFoundError:
    st.error("⚠️ Models not found! Please run `train_model.py` first to train the models.")
    models_loaded = False

if models_loaded:
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["🔮 Make Prediction", "📊 Model Information"])
    
    with tab1:
        st.subheader("Enter Car Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            year = st.slider("Year", min_value=1990, max_value=2024, value=2020)
            fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
            seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
            
        with col2:
            km_driven = st.number_input("Kilometers Driven", min_value=0, value=50000, step=1000)
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
            owner = st.slider("Number of Owners", min_value=1, max_value=4, value=1)
        
        mileage = st.number_input("Mileage (km/l)", min_value=0.0, value=15.0, step=0.5)
        engine = st.number_input("Engine (CC)", min_value=500, value=1200, step=100)
        power = st.number_input("Power (bhp)", min_value=30.0, value=85.0, step=5.0)
        
        # Encode categorical variables
        fuel_mapping = {"Petrol": 0, "Diesel": 1, "CNG": 2}
        seller_mapping = {"Dealer": 0, "Individual": 1}
        transmission_mapping = {"Manual": 0, "Automatic": 1}
        
        fuel_encoded = fuel_mapping[fuel_type]
        seller_encoded = seller_mapping[seller_type]
        transmission_encoded = transmission_mapping[transmission]
        
        # Prepare input data
        input_data = pd.DataFrame({
            'Year': [year],
            'Selling_Price': [0],  # Placeholder
            'Present_Price': [0],  # Placeholder
            'Kms_Driven': [km_driven],
            'Fuel_Type': [fuel_encoded],
            'Seller_Type': [seller_encoded],
            'Transmission': [transmission_encoded],
            'Owner': [owner],
            'Mileage': [mileage],
            'Engine': [engine],
            'Power': [power]
        })
        
        # Drop Selling_Price if it exists in features (it shouldn't)
        input_data = input_data[feature_names]
        
        # Make predictions
        if st.button("🔍 Predict Price", use_container_width=True):
            st.subheader("Prediction Results")
            
            col_lr, col_lasso = st.columns(2)
            
            with col_lr:
                lr_prediction = lin_reg_model.predict(input_data)[0]
                st.metric(
                    label="Linear Regression Prediction",
                    value=f"₹ {lr_prediction:,.2f}",
                    delta=None
                )
            
            with col_lasso:
                lasso_prediction = lasso_model.predict(input_data)[0]
                st.metric(
                    label="Lasso Regression Prediction",
                    value=f"₹ {lasso_prediction:,.2f}",
                    delta=None
                )
            
            # Average prediction
            avg_prediction = (lr_prediction + lasso_prediction) / 2
            st.info(f"**Average Prediction: ₹ {avg_prediction:,.2f}**")
            
            st.success("✅ Prediction completed!")
    
    with tab2:
        st.subheader("Model Information")
        
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.write("**Features Used:**")
            st.write(", ".join(feature_names))
        
        with col_info2:
            st.write("**Model Details:**")
            st.write("- Linear Regression")
            st.write("- Lasso Regression")
        
        st.write("**Dataset Information:**")
        st.write("- Dataset: Car Price Data")
        st.write("- Training/Test Split: 90/10")
        st.write("- Encoded Categorical Variables: Fuel Type, Seller Type, Transmission")
