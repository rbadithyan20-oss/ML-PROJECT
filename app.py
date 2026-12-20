import streamlit as st
import joblib
import pandas as pd


def load_model():
    model = joblib.load("Project_model.pkl")
    academic_le = joblib.load("Acadamic_Encoder.pkl")
    social_le = joblib.load("Social_Encoder.pkl")
    impact_le = joblib.load("Impact_Encoder.pkl")
    scaler = joblib.load("Project_scaler.pkl")
    return model, academic_le, social_le, impact_le, scaler


model, academic_le, social_le, impact_le, scaler = load_model()

st.title("Impact of Social Media on Students' Life")

Age = st.slider("Age", min_value=15, max_value=26, value=19)
Gender = st.selectbox(
    "Gender", ["Female", "Male", "Non-Binary", "Prefer not to say"]
)
Academic_Level = st.selectbox(
    "Academic Level", ["High School", "Undergraduate", "Postgraduate"]
)
Primary_Platform = st.selectbox(
    "Primary Platform",
    ["Instagram", "LinkedIn", "Reddit", "Snapchat", "TikTok", "X (Twitter)", "YouTube"],
)
Daily_Usage_Hours = st.number_input(
    "Daily Usage Hours", min_value=0.9, max_value=14.0, value=4.7, step=0.1
)
Weekend_Extra_Hours = st.number_input(
    "Weekend Extra Hours", min_value=0.0, max_value=4.5, value=1.8, step=0.1
)
Device_Type = st.radio(
    "Device Type", ["Smartphone", "Tablet", "Laptop/PC"], horizontal=True
)
Sleep_Duration_Hours = st.slider(
    "Sleep Duration Hours", min_value=3.0, max_value=10.5, value=6.8, step=0.1
)
Sleep_Quality_Score = st.select_slider(
    "Sleep Quality Score", options=[1, 2, 3, 4, 5], value=3
)
Late_Night_Usage = st.checkbox("Late Night Usage")
Social_Comparison_Frequency = st.selectbox(
    "Social Comparison Frequency",
    ["Never", "Rarely", "Sometimes", "Frequently", "Always"],
)
Perceived_Stress_Score = st.slider(
    "Perceived Stress Score", min_value=0, max_value=40, value=13
)
Mental_Health_Index = st.number_input(
    "Mental Health Index", min_value=20, max_value=98, value=80, step=1
)
Academic_Performance_GPA = st.number_input(
    "Academic Performance GPA", min_value=1.0, max_value=4.0, value=3.4, step=0.01
)

if st.button("Predict Impact"):
    academic_code = academic_le.transform([Academic_Level])[0]
    comparison_code = social_le.transform([Social_Comparison_Frequency])[0]

    input_data = pd.DataFrame({
        "Age": [Age],
        "Academic_Level": [academic_code],
        "Daily_Usage_Hours": [Daily_Usage_Hours],
        "Weekend_Extra_Hours": [Weekend_Extra_Hours],
        "Sleep_Duration_Hours": [Sleep_Duration_Hours],
        "Sleep_Quality_Score": [Sleep_Quality_Score],
        "Social_Comparison_Frequency": [comparison_code],
        "Perceived_Stress_Score": [Perceived_Stress_Score],
        "Mental_Health_Index": [Mental_Health_Index],
        "Academic_Performance_GPA": [Academic_Performance_GPA],
        "Gender": [Gender],
        "Primary_Platform": [Primary_Platform],
        "Device_Type": [Device_Type],
        "Late_Night_Usage": [Late_Night_Usage],
    })

    input_data = pd.get_dummies(
        input_data,
        columns=["Gender", "Primary_Platform", "Device_Type", "Late_Night_Usage"],
        drop_first=False,
        dtype=int,
    )
    input_data = input_data.reindex(columns=model.feature_names_in_, fill_value=0)

    numeric_columns = [
        "Age",
        "Daily_Usage_Hours",
        "Weekend_Extra_Hours",
        "Sleep_Duration_Hours",
        "Perceived_Stress_Score",
        "Mental_Health_Index",
        "Academic_Performance_GPA",
    ]
    input_data[numeric_columns] = input_data[numeric_columns].astype(float)
    scaled_data = scaler.transform(input_data[numeric_columns])
    input_data[numeric_columns] = scaled_data

    result = model.predict(input_data)[0]
    impact = impact_le.inverse_transform([int(result)])[0]

    st.subheader("Prediction Result")
    st.success(f"Overall Impact: {impact}")

    probability = model.predict_proba(input_data)[0]
    class_names = impact_le.inverse_transform(model.classes_)

    st.write("Prediction probabilities:")
    for name, value in zip(class_names, probability):
        st.write(f"{name}: {value:.1%}")
