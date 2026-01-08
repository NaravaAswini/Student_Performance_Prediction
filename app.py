import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import base64

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

# ---------------- BACKGROUND IMAGE ----------------
def add_bg_image(image_file):
    with open(image_file, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_bg_image("bg.jpg")

# ---------------- LOAD DATA & TRAIN MODEL ----------------
data = pd.read_csv("student_data.csv")
X = data[['Study_Hours', 'Attendance', 'Internal_Marks']]
y = data['Final_Score']

model = LinearRegression()
model.fit(X, y)

# ---------------- SIDEBAR ----------------
st.sidebar.title("🎓 Input Panel")

option = st.sidebar.radio(
    "Select Prediction Mode",
    ["Single Student Prediction", "School Student File Upload"]
)

# ================= SINGLE STUDENT MODE =================
if option == "Single Student Prediction":

    st.sidebar.subheader("Enter Student Details")

    study_hours = st.sidebar.slider("📘 Study Hours / Day", 0, 24, 6)
    attendance = st.sidebar.slider("🏫 Attendance (%)", 50, 100, 85)
    internal_marks = st.sidebar.slider("📝 Internal Marks", 30, 100, 70)

    predict_btn = st.sidebar.button("🎯 Predict Score")

    st.markdown(
        "<h1 style='text-align:center; color:brown;'>Student Performance Prediction</h1>",
        unsafe_allow_html=True
    )

    if predict_btn:
        score = model.predict([[study_hours, attendance, internal_marks]])[0]
        score = max(0, min(score, 100))

        if score < 40:
            color = "red"
            label = "At Risk"
        elif score < 60:
            color = "orange"
            label = "Average"
        else:
            color = "green"
            label = "Good"

        st.markdown(
            f"""
            <div style="
                background-color: rgba(255,255,255,0.9);
                padding:30px;
                border-radius:15px;
                border-left:10px solid {color};
                text-align:center;
            ">
                <h2 style='color:{color};'>Predicted Final Score</h2>
                <h1 style='color:{color};'>{score:.2f}</h1>
                <p>{label} Performance</p>
            </div>
            """,
            unsafe_allow_html=True
        )

# ================= FILE UPLOAD MODE =================
else:
    st.markdown(
        "<h1 style='text-align:center; color:brown;'>School Student Performance Prediction</h1>",
        unsafe_allow_html=True
    )

    st.info(
        """
        📂 Upload a CSV file with the following columns:
        - Study_Hours
        - Attendance
        - Internal_Marks
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Student CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:
        student_df = pd.read_csv(uploaded_file)

        required_columns = {'Study_Hours', 'Attendance', 'Internal_Marks'}

        if not required_columns.issubset(student_df.columns):
            st.error("❌ CSV file format is incorrect. Please check column names.")
        else:
            predictions = model.predict(
                student_df[['Study_Hours', 'Attendance', 'Internal_Marks']]
            )

            student_df['Predicted_Final_Score'] = predictions.round(2)

            st.success("✅ Predictions generated successfully!")
            st.subheader("📊 Student Performance Results")

            st.dataframe(student_df, use_container_width=True)

            # Download option
            csv = student_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇️ Download Predicted Results",
                data=csv,
                file_name="student_predictions.csv",
                mime="text/csv"
            )

# ---------------- FOOTER ----------------
st.markdown(
    """
    <hr>
    <p style='text-align:center; color:blue; font-size:33px;'>
    Student Performance Analytics System
    </p>
    """,
    unsafe_allow_html=True
)
