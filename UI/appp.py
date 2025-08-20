
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Heart Disease Risk", layout="centered")
st.title("Heart Disease Risk Predictor (UCI Cleveland)")

model = joblib.load(r"E:\\Heart-disease-project\\Models\\final_model (3).pkl")

def user_inputs():
    age = st.number_input("Age", 20, 100, 55)
    sex = st.selectbox("Sex (1=male, 0=female)", [1, 0])
    cp = st.selectbox("Chest Pain Type (0-3)", [0,1,2,3])
    trestbps = st.number_input("Resting Blood Pressure", 80, 220, 130)
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 246)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (1=True, 0=False)", [1,0])
    restecg = st.selectbox("Resting ECG (0-2)", [0,1,2])
    thalach = st.number_input("Max Heart Rate Achieved", 70, 220, 150)
    exang = st.selectbox("Exercise Induced Angina (1=True, 0=False)", [1,0])
    oldpeak = st.number_input("ST Depression (oldpeak)", 0.0, 10.0, 1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment (0-2)", [0,1,2])
    ca = st.selectbox("Number of Major Vessels Colored by Fluoroscopy (0-3)", [0,1,2,3])
    thal = st.selectbox("Thal (3=normal, 6=fixed defect, 7=reversible defect)", [3,6,7])
    data = {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol, 'fbs': fbs,
        'restecg': restecg, 'thalach': thalach, 'exang': exang, 'oldpeak': oldpeak,
        'slope': slope, 'ca': ca, 'thal': thal
    }
    return pd.DataFrame([data])

df_input = user_inputs()

if st.button("Predict Risk"):
    proba = model.predict_proba(df_input)[0,1]
    pred = int(proba >= 0.5)
    st.subheader(f"Estimated Risk Probability: {proba:.3f}")
    st.write("Prediction:", "Disease" if pred==1 else "No Disease")
    st.progress(int(proba*100))
