import streamlit as st
import joblib


st.title("IMPACT OF SOCIAL MEDIA ON STUDENTS LIFE")

def load_model():
    model= joblib.load('Project_model.pkl')
    le= joblib.load('Project_Encoder.pkl')
    scaler= joblib.load('Project_scaler.pkl')
    return model, le, scaler
model, le, scaler=load_model()
Age=st.slider("Age",min_value=1,max_value=30,value=15,key="age")
Gender=st.selectbox("Gender",["Male","Female","Non-Binary","Prefer not to say"],key="gender")
Academic_Level=st.selectbox("Academic Level",["High School","Undergraduate","Graduate"],key="academic_level")
Primary_Platform=st.selectbox("Primary Platform",["Reddit","Instagram","X (Twitter)","Snapchat","TikTok","LinkedIn","YouTube"],key="primary_platform")
Daily_Usage_Hours=st.number_input("Daily Usage Hours",min_value=1.0,max_value=20.0,value=2.0,key="daily_usage_hours")
Weekend_Extra_Hours=st.number_input("Weekend Extra Hours",min_value=0.0,max_value=10.0,value=1.0,key="weekend_extra_hours")
Device_Type=st.selectbox("Device Type",["Smartphone","Tablet","Laptop/PC"],key="device_type")
Sleep_Duration_Hours=st.number_input("Sleep Duration Hours",min_value=1.0,max_value=12.0,value=7.0,key="sleep_duration_hours")
Sleep_Quality_Score=st.slider("Sleep Quality Score",min_value=1,max_value=5,value=3,key="sleep_quality_score")
Late_Night_Usage=st.radio("Late Night Usage",["Yes","No"],key="late_night_usage")
Social_Comparison_Frequency=st.radio("Social Comparison Frequency",["Never","Rarely","Sometimes","Frequently","Always"],key="social_comparison_frequency")
Perceived_Stress_Score=st.slider("Perceived Stress Score",min_value=1,max_value=40,value=20,key="perceived_stress_score")
Mental_Health_Index=st.slider("Mental Health Index",min_value=1,max_value=100,value=50,key="mental_health_index")
Academic_Performance_GPA=st.number_input("Academic Performance (GPA)",min_value=0.0,max_value=5.0,value=3.0,key="academic_performance_gpa")
