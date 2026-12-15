

import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Load saved model and preprocessor
@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("models/preprocessor.pkl")
    model = tf.keras.models.load_model("models/model.keras")
    return preprocessor, model

preprocessor, model = load_artifacts()

# Custom CSS
st.markdown("""
<style>
.stApp {
    background: #080D14;
    color: #FFFFFF;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1, h2, h3, p, label {
    color: #FFFFFF !important;
}

.hero {
    background: linear-gradient(120deg, #102638, #124B52);
    border: 1px solid #28747A;
    border-radius: 18px;
    padding: 28px;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 34px;
    margin-bottom: 8px;
}

.hero p {
    color: #C7E7E5 !important;
    font-size: 16px;
}

.section-label {
    color: #48E0CC !important;
    font-size: 20px;
    font-weight: 700;
    margin-bottom: 15px;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background-color: #17232F;
    color: white;
    border-radius: 8px;
}

div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label {
    color: #FFFFFF !important;
}

.stButton > button {
    background: linear-gradient(90deg, #168F83, #25B99D);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    width: 100%;
    height: 48px;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #20AA9A, #32D2B2);
    color: white;
    border: none;
}

/* Prediction result card */
.prediction-result {
    padding: 25px;
    border-radius: 15px;
    margin: 20px 0;
    text-align: center;
}

.prediction-result p {
    color: #FFFFFF !important;
    font-size: 25px !important;
    font-weight: 800 !important;
    margin: 0 !important;
}

.prediction-result small {
    display: block;
    color: #FFFFFF !important;
    font-size: 14px;
    margin-top: 10px;
}

.churn-result {
    background: #51252B;
    border: 2px solid #FF6B6B;
}

.stay-result {
    background: #164638;
    border: 2px solid #35C99A;
}

/* Metric cards */
div[data-testid="stMetric"] {
    background: #14232C;
    border: 1px solid #28747A;
    padding: 22px;
    border-radius: 12px;
    min-height: 115px;
}

div[data-testid="stMetricLabel"] {
    color: #C7E7E5 !important;
}

div[data-testid="stMetricLabel"] p {
    color: #C7E7E5 !important;
    font-size: 15px !important;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 30px !important;
}

/* Probability labels */
.probability-label {
    color: #FFFFFF !important;
    font-size: 16px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 5px;
}

div[data-testid="stProgressBar"] {
    background-color: #263D49;
}

hr {
    border-color: #263D49;
}

</style>
""", unsafe_allow_html=True)


# Dashboard heading
st.markdown("""
<div class="hero">
    <h1>Customer Churn Prediction</h1>
    <p>Analyze customer details and predict the likelihood of customer churn.</p>
</div>
""", unsafe_allow_html=True)


# Customer input section
st.markdown(
    '<p class="section-label">Customer Information</p>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", min_value=1, max_value=100, value=30)
    gender = st.selectbox("Gender", ["Male", "Female"])
    tenure = st.number_input("Tenure (Months)", min_value=0, value=12)

with col2:
    usage_frequency = st.number_input(
        "Usage Frequency", min_value=0, value=10
    )
    support_calls = st.number_input(
        "Support Calls", min_value=0, value=2
    )
    payment_delay = st.number_input(
        "Payment Delay (Days)", min_value=0, value=5
    )

with col3:
    contract_length = st.selectbox(
        "Contract Length",
        ["Monthly", "Quarterly", "Annual"]
    )
    total_spend = st.number_input(
        "Total Spend", min_value=0.0, value=500.0
    )

st.divider()


# Prediction threshold
st.markdown(
    '<p class="section-label">Prediction Settings</p>',
    unsafe_allow_html=True
)

threshold = st.slider(
    "Churn Prediction Threshold",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05
)

st.caption(
    "A customer is classified as likely to churn when "
    "the predicted churn score is greater than or equal to the threshold."
)


# Prediction
if st.button("Predict Customer Churn"):

    input_data = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Tenure": tenure,
        "Usage Frequency": usage_frequency,
        "Support Calls": support_calls,
        "Payment Delay": payment_delay,
        "Contract Length": contract_length,
        "Total Spend": total_spend
    }])

    # Preprocess input
    transformed_data = preprocessor.transform(input_data)

    # Predict
    churn_probability = float(
        model.predict(transformed_data, verbose=0)[0][0]
    )

    stay_probability = 1 - churn_probability

    prediction = int(churn_probability >= threshold)

    st.divider()

    # Prediction Results
    st.markdown(
        '<p class="section-label">Prediction Results</p>',
        unsafe_allow_html=True
    )

    if prediction == 1:
        st.markdown("""
            <div class="prediction-result churn-result">
                <p>⚠️ CUSTOMER IS LIKELY TO CHURN</p>
                <small>Attention required: This customer may leave the service.</small>
            </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
            <div class="prediction-result stay-result">
                <p>✓ CUSTOMER IS LIKELY TO STAY</p>
                <small>Good sign: This customer is predicted to remain with the service.</small>
            </div>
        """, unsafe_allow_html=True)

    # Probability metrics
    result1, result2 = st.columns(2)

    with result1:
        st.metric(
            label="Churn Score",
            value=f"{churn_probability * 100:.2f}%"
        )

    with result2:
        st.metric(
            label="Stay Score",
            value=f"{stay_probability * 100:.2f}%"
        )

    # Probability visualization
    st.markdown("### Probability Distribution")

    st.markdown(
        f'<p class="probability-label">Churn Score: {churn_probability * 100:.2f}%</p>',
        unsafe_allow_html=True
    )
    st.progress(churn_probability)

    st.markdown(
        f'<p class="probability-label">Stay Score: {stay_probability * 100:.2f}%</p>',
        unsafe_allow_html=True
    )
    st.progress(stay_probability)

    st.caption(
        "Scores are model outputs and are not guaranteed real-world probabilities."
    )
