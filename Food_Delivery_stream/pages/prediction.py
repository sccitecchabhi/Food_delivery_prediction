
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Food Delivery Prediction",
    page_icon="🛵",
    layout="wide"
)

st.title("🛵 Food Delivery Time Prediction")

st.markdown(
    "Enter delivery information to predict "
    "the estimated delivery time."
)

st.markdown("---")

# -----------------------------------------
# PATH CONFIGURATION
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")

DATA_PATH = os.path.join(
    BASE_DIR,
    "food_delivery_clean.csv"
)

# -----------------------------------------
# MODEL CONFIGURATION
# -----------------------------------------

MODEL_FILES = {
    "Linear Regression": (
        "Linear_Model.pkl",
        "Linear_Metrics.pkl"
    ),

    "Random Forest": (
        "Random_forest_Model.pkl",
        "Random_forest_Metrics.pkl"
    ),

    "Tuned Random Forest": (
        "Random_forest_tuned_Model.pkl",
        "Random_forest_tuned_Metrics.pkl"
    ),

    "Gradient Boosting": (
        "Gradientboost_Model.pkl",
        "Gradientboost_Metrics.pkl"
    ),

    "Tuned Gradient Boosting": (
        "Gradientboost_tuned_Model.pkl",
        "Gradientboost_tuned_Metrics.pkl"
    )
}

# -----------------------------------------
# LOAD DATA AND MODELS
# -----------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():

    models = {}
    metrics = {}

    for name, files in MODEL_FILES.items():

        model_path = os.path.join(
            MODEL_DIR,
            files[0]
        )

        metrics_path = os.path.join(
            MODEL_DIR,
            files[1]
        )

        models[name] = joblib.load(model_path)
        metrics[name] = joblib.load(metrics_path)

    return models, metrics


try:
    df = load_data()
    models, metrics = load_models()

except Exception as e:
    st.error(f"Error loading data or models: {e}")
    st.stop()

# -----------------------------------------
# GET INPUT FEATURES
# -----------------------------------------

first_model = next(iter(models.values()))

try:
    feature_columns = list(first_model.feature_names_in_)

except AttributeError:
    try:
        feature_columns = list(
            first_model.best_estimator_.feature_names_in_
        )
    except AttributeError:
        st.error(
            "Could not identify model input features. "
            "Please check the saved model."
        )
        st.stop()

# -----------------------------------------
# USER INPUT
# -----------------------------------------

st.subheader("1. Enter Delivery Details")

input_data = {}

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    for index, feature in enumerate(feature_columns):

        container = col1 if index % 2 == 0 else col2

        with container:

            if feature not in df.columns:

                st.error(
                    f"Feature '{feature}' not found in dataset."
                )
                st.stop()

            if feature in numeric_cols:

                series = pd.to_numeric(
                    df[feature],
                    errors="coerce"
                ).dropna()

                if series.empty:
                    st.error(
                        f"No valid numerical values for {feature}"
                    )
                    st.stop()

                median_value = float(series.median())

                minimum = float(series.min())
                maximum = float(series.max())

                if minimum == maximum:
                    input_data[feature] = st.number_input(
                        feature,
                        value=median_value
                    )
                else:
                    input_data[feature] = st.number_input(
                        feature,
                        min_value=minimum,
                        max_value=maximum,
                        value=median_value
                    )

            else:

                options = (
                    df[feature]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                if options:

                    input_data[feature] = st.selectbox(
                        feature.replace("_", " ").title(),
                        options
                    )

                else:

                    input_data[feature] = st.text_input(
                        feature.replace("_", " ").title()
                    )

    submitted = st.form_submit_button(
        "🚀 Predict Delivery Time",
        use_container_width=True
    )

# -----------------------------------------
# PREDICTION
# -----------------------------------------

if submitted:

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    st.markdown("---")
    st.subheader("2. Model Predictions")

    predictions = {}

    for name, model in models.items():

        try:

            prediction = float(
                np.asarray(
                    model.predict(input_df)
                ).reshape(-1)[0]
            )

            predictions[name] = prediction

        except Exception as e:

            st.error(
                f"{name} prediction failed: {e}"
            )

    if predictions:

        prediction_df = pd.DataFrame({
            "Model": list(predictions.keys()),
            "Predicted Delivery Time (Minutes)": [
                round(v, 2) for v in predictions.values()
            ]
        })

        st.dataframe(
            prediction_df,
            use_container_width=True,
            hide_index=True
        )

        # ---------------------------------
        # BEST MODEL
        # ---------------------------------

        st.markdown("---")
        st.subheader("3. Best Model Performance")

        available_metrics = []

        for name, metric in metrics.items():

            available_metrics.append({
                "Model": name,
                "MAE": metric.get("MAE", np.nan),
                "RMSE": metric.get("RMSE", np.nan),
                "MSE": metric.get("MSE", np.nan),
                "R2 Score": metric.get("R2_Score", np.nan)
            })

        performance_df = pd.DataFrame(
            available_metrics
        )

        performance_df = performance_df.sort_values(
            by="RMSE",
            ascending=True
        )

        st.dataframe(
            performance_df.round(3),
            use_container_width=True,
            hide_index=True
        )

        # ---------------------------------
        # BEST MODEL RESULT
        # ---------------------------------

        best_model_name = performance_df.iloc[0]["Model"]

        best_prediction = predictions.get(
            best_model_name
        )

        st.markdown("---")

        st.subheader("🏆 Recommended Model")

        if best_prediction is not None:

            st.success(
                f"Best Model: {best_model_name}"
            )

            st.metric(
                "Estimated Delivery Time",
                f"{best_prediction:.2f} Minutes"
            )

        # ---------------------------------
        # MODEL COMPARISON
        # ---------------------------------

        st.markdown("---")
        st.subheader("4. Model Prediction Comparison")

        st.bar_chart(
            prediction_df.set_index("Model")
        )

        # ---------------------------------
        # METRIC COMPARISON
        # ---------------------------------

        st.subheader("5. Model Evaluation Comparison")

        st.markdown(
            """
            - **MAE:** Average absolute prediction error.
            - **RMSE:** Penalizes larger prediction errors.
            - **MSE:** Mean squared prediction error.
            - **R² Score:** Explains the proportion of variance captured by the model.
            """
        )

        st.bar_chart(
            performance_df.set_index("Model")[
                ["MAE", "RMSE"]
            ]
        )

        st.bar_chart(
            performance_df.set_index("Model")[
                ["R2 Score"]
            ]
        )

        st.info(
            "Model performance metrics are calculated "
            "on the test dataset used during training. "
            "They are not recalculated for this individual input."
        )

else:

    st.info(
        "Enter the delivery details and click Predict "
        "to see the results from all five models."
    )
