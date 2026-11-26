
import os
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Student Performance AI",
    page_icon="📊",
    layout="wide"
)

# File paths
MODEL_PATH = "models/student_model.pkl"
FEATURE_PATH = "models/model_features.pkl"
METRICS_PATH = "models/evaluation_metrics.json"
DATA_PATH = "dataset/student_data.csv"
REPORT_DIR = "reports"

# Application title
st.title("Student Performance Prediction System")
st.caption("Beginner AI & Data Science project | Regression dashboard")

# Check that model training has been completed
if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_PATH):
    st.error("Trained model not found. First run: python train_model.py")
    st.stop()

# Load trained model and features
model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURE_PATH)

# Sidebar navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page",
    ["Overview", "Manual Prediction", "CSV Prediction", "Model Insights"]
)

# Load dataset
if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = pd.DataFrame()


# --------------------------------------------------
# PAGE 1: OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Dataset Overview")

    if not df.empty:

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Students", f"{len(df):,}")

        col2.metric(
            "Average Final Marks",
            f"{df['final_marks'].mean():.2f}"
        )

        col3.metric(
            "Average Attendance",
            f"{df['attendance'].mean():.1f}%"
        )

        st.subheader("Dataset Preview")
        st.dataframe(df.head(20), use_container_width=True)

        st.subheader("Final Marks Distribution")

        fig, ax = plt.subplots(figsize=(9, 4))

        sns.histplot(
            df["final_marks"],
            bins=20,
            kde=True,
            ax=ax
        )

        ax.set_xlabel("Final Marks")
        ax.set_ylabel("Number of Students")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Study Hours vs Final Marks")

        fig, ax = plt.subplots(figsize=(9, 4))

        sns.scatterplot(
            data=df,
            x="study_hours",
            y="final_marks",
            ax=ax
        )

        ax.set_xlabel("Daily Study Hours")
        ax.set_ylabel("Final Marks")

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.warning("Dataset not found. Run python generate_dataset.py")


# --------------------------------------------------
# PAGE 2: MANUAL PREDICTION
# --------------------------------------------------

elif page == "Manual Prediction":

    st.header("Predict One Student's Marks")
    st.write("Enter the student's information.")

    col1, col2 = st.columns(2)

    with col1:

        study_hours = st.number_input(
            "Daily Study Hours",
            min_value=1.0,
            max_value=10.0,
            value=5.0,
            step=0.5
        )

        attendance = st.slider(
            "Attendance (%)",
            40,
            100,
            85
        )

        previous_marks = st.slider(
            "Previous Marks",
            0,
            100,
            70
        )

    with col2:

        assignment_score = st.slider(
            "Assignment Score",
            0,
            100,
            80
        )

        sleep_hours = st.number_input(
            "Sleep Hours",
            min_value=4.0,
            max_value=10.0,
            value=7.0,
            step=0.5
        )

    if st.button("Predict Final Marks", type="primary"):

        input_df = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "sleep_hours": sleep_hours
        }])[features]

        prediction = float(model.predict(input_df)[0])

        prediction = max(0.0, min(100.0, prediction))

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Final Marks",
            f"{prediction:.2f} / 100"
        )

        if prediction >= 40:
            st.success(
                "Predicted category: Pass (sample threshold = 40)"
            )
        else:
            st.warning(
                "Predicted category: Below 40 (sample threshold)"
            )

        st.progress(int(round(prediction)))

        st.caption(
            "This is a model estimate, not an official result or guarantee."
        )


# --------------------------------------------------
# PAGE 3: CSV PREDICTION
# --------------------------------------------------

elif page == "CSV Prediction":

    st.header("Batch Prediction from CSV")

    st.write(
        "Upload a CSV with the five input feature columns. "
        "The application will add predicted_final_marks."
    )

    template = pd.DataFrame([{
        "study_hours": 5,
        "attendance": 85,
        "previous_marks": 70,
        "assignment_score": 80,
        "sleep_hours": 7
    }])

    st.download_button(
        "Download sample input CSV",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="student_input_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload student CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            upload_df = pd.read_csv(uploaded_file)

            missing = [
                col for col in features
                if col not in upload_df.columns
            ]

            if missing:

                st.error(f"Required columns missing: {missing}")

            elif upload_df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                input_df = upload_df[features].copy()

                input_df = input_df.apply(
                    pd.to_numeric,
                    errors="coerce"
                )

                if input_df.isnull().any().any():

                    st.error(
                        "Feature columns contain blank or non-numeric values. "
                        "Correct the CSV and upload it again."
                    )

                else:

                    result_df = upload_df.copy()

                    result_df["predicted_final_marks"] = model.predict(
                        input_df
                    )

                    result_df["predicted_final_marks"] = (
                        result_df["predicted_final_marks"]
                        .clip(0, 100)
                        .round(2)
                    )

                    st.success("Predictions completed!")

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    st.download_button(
                        "Download prediction results",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="student_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(f"Could not read this CSV: {error}")


# --------------------------------------------------
# PAGE 4: MODEL INSIGHTS
# --------------------------------------------------

elif page == "Model Insights":

    st.header("Model Evaluation and Insights")

    if os.path.exists(METRICS_PATH):

        with open(METRICS_PATH, "r") as file:

            metrics = json.load(file)

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{metrics['MAE']:.2f}")

        col2.metric("RMSE", f"{metrics['RMSE']:.2f}")

        col3.metric("R2 Score", f"{metrics['R2']:.3f}")

        st.caption(
            f"Evaluation used {metrics['test_rows']} held-out test rows."
        )

    else:

        st.warning(
            "Metrics not found. Run python train_model.py first."
        )

    # Display saved plots
    plots = [
        ("Actual vs Predicted", "actual_vs_predicted.png"),
        ("Feature Importance", "feature_importance.png"),
        ("Correlation Heatmap", "correlation_heatmap.png")
    ]

    for title, filename in plots:

        path = os.path.join(REPORT_DIR, filename)

        if os.path.exists(path):

            st.subheader(title)

            st.image(
                path,
                use_container_width=True
            )

    st.info(
        "Feature importance describes how the fitted Random Forest used "
        "features. It does not prove cause and effect."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Educational demonstration only. Do not use this synthetic model "
    "for real student grading, admissions or high-impact decisions."
)
