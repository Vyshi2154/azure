from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "titanic_model (3).pkl"
FEATURES_PATH = BASE_DIR / "model_features (2).pkl"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    model_features = joblib.load(FEATURES_PATH)
    return model, list(model_features)


model, model_features = load_artifacts()

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")
st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
    sex = st.radio("Sex", ["male", "female"])
    age = st.slider("Age", 0.0, 80.0, 28.0)
    embarked = st.selectbox("Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"])

with col2:
    fare = st.number_input("Fare Paid ($)", value=15.0, min_value=0.0)
    sibsp = st.number_input("Siblings / Spouses aboard", value=0, min_value=0, step=1)
    parch = st.number_input("Parents / Children aboard", value=0, min_value=0, step=1)

if st.button("Predict Survival", type="primary"):
    is_alone = int(sibsp == 0 and parch == 0)
    is_male = int(sex == "male")
    is_adult_male = int(is_male and age >= 16)

    input_data = {
        "pclass": int(pclass),
        "age": float(age),
        "sibsp": int(sibsp),
        "parch": int(parch),
        "fare": float(fare),
        "adult_male": is_adult_male,
        "alone": is_alone,
        "sex_male": int(sex == "male"),
        "embarked_Q": int(embarked == "Queenstown"),
        "embarked_S": int(embarked == "Southampton"),
        "who_man": int(sex == "male" and age >= 16),
        "who_woman": int(sex == "female" and age >= 16),
    }

    features = [col for col in model_features if col != "embark_town"]
    missing_cols = [col for col in features if col not in input_data]

    if missing_cols:
        st.error(f"Missing expected input features: {missing_cols}")
    else:
        input_df = pd.DataFrame([input_data])[features]
        prediction = model.predict(input_df)[0]
        prob_survived = model.predict_proba(input_df)[0][1]

        st.divider()
        if prediction == 1:
            st.success(f"**Survived!** Survival Chance: **{prob_survived * 100:.1f}%**")
        else:
            st.error(f"**Did not survive.** Survival Chance: **{prob_survived * 100:.1f}%**")
