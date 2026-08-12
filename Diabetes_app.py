import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

body {
    background-color: #f5f7fb;
}

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #1e3a8a;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #64748b;
    margin-bottom: 30px;
}

.section-title {
    font-size: 24px;
    font-weight: bold;
    color: #1e293b;
    margin-top: 15px;
    margin-bottom: 15px;
}

.info-card {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.08);
    margin-bottom: 25px;
}

.result-card {
    padding: 25px;
    border-radius: 15px;
    text-align: center;
    margin-top: 25px;
}

.result-title {
    font-size: 22px;
    font-weight: bold;
}

.result-text {
    font-size: 32px;
    font-weight: bold;
    margin-top: 10px;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 30px;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">🩺 Diabetes Prediction System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Machine Learning using Logistic Regression</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("diabetes.csv")


# ============================================================
# SEPARATE FEATURES AND TARGET
# ============================================================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]


# ============================================================
# SPLIT THE DATASET
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================================
# TRAIN THE MODEL
# ============================================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)


# ============================================================
# TEST THE MODEL
# ============================================================

y_pred = model.predict(X_test)


# ============================================================
# CALCULATE ACCURACY
# ============================================================

accuracy = accuracy_score(y_test, y_pred)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.markdown('<div class="info-card">', unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">📊 Model Information</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Algorithm",
        "Logistic Regression"
    )

with col2:
    st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

with col3:
    st.metric(
        "Dataset Records",
        len(df)
    )

st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PATIENT DETAILS
# ============================================================

st.markdown('<div class="info-card">', unsafe_allow_html=True)

st.markdown(
    '<div class="section-title">👤 Patient Information</div>',
    unsafe_allow_html=True
)

st.write("Enter the patient's details below to make a prediction.")


# ============================================================
# INPUT FIELDS
# ============================================================

col1, col2 = st.columns(2)


with col1:

    pregnancies = st.number_input(
        "Pregnancies",
        min_value=0,
        value=2,
        step=1
    )

    glucose = st.number_input(
        "Glucose",
        min_value=0,
        value=120,
        step=1
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        min_value=0,
        value=70,
        step=1
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        min_value=0,
        value=20,
        step=1
    )


with col2:

    insulin = st.number_input(
        "Insulin",
        min_value=0,
        value=80,
        step=1
    )

    bmi = st.number_input(
        "BMI",
        min_value=0.0,
        value=25.5,
        step=0.1
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        value=0.4,
        step=0.01
    )

    age = st.number_input(
        "Age",
        min_value=1,
        value=35,
        step=1
    )


st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔍 Predict Diabetes",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    # Same patient_data structure as your original code

    patient_data = pd.DataFrame({
        "Pregnancies": [pregnancies],
        "Glucose": [glucose],
        "BloodPressure": [blood_pressure],
        "SkinThickness": [skin_thickness],
        "Insulin": [insulin],
        "BMI": [bmi],
        "DiabetesPedigreeFunction": [diabetes_pedigree],
        "Age": [age]
    })


    # Predict

    prediction = model.predict(patient_data)


    # ========================================================
    # DISPLAY PATIENT DETAILS
    # ========================================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📋 Patient Details</div>',
        unsafe_allow_html=True
    )

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:

        st.write(
            f"**Pregnancies:** {pregnancies}"
        )

        st.write(
            f"**Glucose:** {glucose}"
        )

        st.write(
            f"**Blood Pressure:** {blood_pressure}"
        )

        st.write(
            f"**Skin Thickness:** {skin_thickness}"
        )


    with detail_col2:

        st.write(
            f"**Insulin:** {insulin}"
        )

        st.write(
            f"**BMI:** {bmi}"
        )

        st.write(
            f"**Diabetes Pedigree Function:** {diabetes_pedigree}"
        )

        st.write(
            f"**Age:** {age}"
        )


    # ========================================================
    # DISPLAY PREDICTION RESULT
    # ========================================================

    st.markdown("---")

    st.markdown(
        '<div class="section-title">🔮 Prediction Result</div>',
        unsafe_allow_html=True
    )


    if prediction[0] == 1:

        st.error(
            "⚠️ Prediction: Diabetic"
        )

        st.warning(
            "The model predicts that the patient may have diabetes."
        )

    else:

        st.success(
            "✅ Prediction: Not Diabetic"
        )

        st.info(
            "The model predicts that the patient is not diabetic."
        )


    # ========================================================
    # MODEL ACCURACY
    # ========================================================

    st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">Machine Learning Project | Diabetes Prediction using Logistic Regression</div>',
    unsafe_allow_html=True
)