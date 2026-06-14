import streamlit as st
import pandas as pd
import joblib
import time

# Page Config
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.title {
    text-align: center;
    color: #ff4b4b;
    font-size: 42px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: gray;
    margin-bottom: 30px;
}
.result-box {
    padding: 20px;
    border-radius: 12px;
    text-align: center;
    font-size: 22px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Load Files
model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")

# Header
st.markdown("<div class='title'>❤️ Heart Disease Prediction System</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='subtitle'>Predict heart disease risk using Machine Learning</div>",
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:
    st.header("ℹ️ About Project")
    st.info(
        """
        This application uses a trained KNN Machine Learning model
        to predict the risk of heart disease.

        Developed by **Nikita Rajput**
        """
    )

# Inputs
st.subheader("📋 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 40)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox(
        "Chest Pain Type",
        ["ATA", "NAP", "TA", "ASY"]
    )
    resting_bp = st.number_input(
        "Resting Blood Pressure (mm Hg)",
        min_value=80,
        max_value=250,
        value=120
    )
    fasting_bs = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dL",
        [0, 1]
    )

with col2:
    cholesterol = st.number_input(
        "Cholesterol (mg/dL)",
        min_value=100,
        max_value=700,
        value=200
    )
    resting_ecg = st.selectbox(
        "Resting ECG",
        ["Normal", "ST", "LVH"]
    )
    max_hr = st.slider(
        "Maximum Heart Rate",
        60,
        220,
        150
    )
    exercise_angina = st.selectbox(
        "Exercise Induced Angina",
        ["Y", "N"]
    )
    oldpeak = st.slider(
        "Oldpeak (ST Depression)",
        0.0,
        6.0,
        1.0
    )
    st_slope = st.selectbox(
        "ST Slope",
        ["Up", "Flat", "Down"]
    )

# Metrics Preview
st.subheader("📊 Quick Summary")

m1, m2, m3 = st.columns(3)

m1.metric("Age", age)
m2.metric("Cholesterol", cholesterol)
m3.metric("Max Heart Rate", max_hr)

# Predict Button
predict = st.button(
    "🔍 Predict Heart Disease Risk",
    use_container_width=True
)

if predict:

    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    with st.spinner("Analyzing Patient Data..."):
        time.sleep(2)

        scaled_input = scaler.transform(input_df)
        prediction = model.predict(scaled_input)[0]

    st.markdown("---")

    if prediction == 1:
        st.markdown("""
        <div style="
            background-color:#22c55e;
            color:white;
            padding:25px;
            border-radius:12px;
            text-align:center;">
            <h2>⚠️ High Risk of Heart Disease</h2>
            <p>Please consult a cardiologist for further diagnosis.</p>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div style="
           background-color:#22c55e;
            color:white;
            padding:25px;
            border-radius:12px;
            text-align:center;">
            <h2>✅ Low Risk of Heart Disease</h2>
            <p>Your heart health appears to be in a safer range.</p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown(
    "<center>Made with ❤️ by Nikita Rajput</center>",
    unsafe_allow_html=True
)