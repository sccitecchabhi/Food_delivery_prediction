
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Food Delivery EDA",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Exploratory Data Analysis")
st.markdown(
    "### Understanding Food Delivery Dataset"
)

st.markdown("---")

# -----------------------------------------
# LOAD DATA
# -----------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "food_delivery_clean.csv"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

# -----------------------------------------
# DATASET OVERVIEW
# -----------------------------------------

st.subheader("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Records", f"{df.shape[0]:,}")

with col2:
    st.metric("Total Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

with col4:
    st.metric("Duplicate Rows", int(df.duplicated().sum()))

st.markdown("---")

# -----------------------------------------
# DATA PREVIEW
# -----------------------------------------

st.subheader("2. Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

with st.expander("View Complete Dataset"):
    st.dataframe(df, use_container_width=True)

# -----------------------------------------
# STATISTICAL SUMMARY
# -----------------------------------------

st.markdown("---")
st.subheader("3. Statistical Summary")

st.dataframe(
    df.describe(include="all").T,
    use_container_width=True
)

# -----------------------------------------
# MISSING VALUES
# -----------------------------------------

st.markdown("---")
st.subheader("4. Missing Value Analysis")

missing = df.isnull().sum()

missing_df = pd.DataFrame({
    "Column": missing.index,
    "Missing Values": missing.values,
    "Missing Percentage": (
        missing.values / len(df) * 100
    ).round(2)
})

missing_df = missing_df[
    missing_df["Missing Values"] > 0
].sort_values(
    by="Missing Values",
    ascending=False
)

if missing_df.empty:
    st.success("No missing values found in the cleaned dataset.")
else:
    st.dataframe(
        missing_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=missing_df,
        x="Missing Values",
        y="Column",
        ax=ax
    )

    ax.set_title("Missing Values by Column")
    st.pyplot(fig)
    plt.close(fig)

# -----------------------------------------
# NUMERICAL ANALYSIS
# -----------------------------------------

st.markdown("---")
st.subheader("5. Numerical Feature Analysis")

numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

if numeric_cols:

    selected_num = st.selectbox(
        "Select Numerical Column",
        numeric_cols
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        data=df,
        x=selected_num,
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_num}")

    st.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.boxplot(
        data=df,
        x=selected_num,
        ax=ax
    )

    ax.set_title(f"Boxplot of {selected_num}")

    st.pyplot(fig)
    plt.close(fig)

# -----------------------------------------
# CATEGORICAL ANALYSIS
# -----------------------------------------

st.markdown("---")
st.subheader("6. Categorical Feature Analysis")

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

if categorical_cols:

    selected_cat = st.selectbox(
        "Select Categorical Column",
        categorical_cols
    )

    category_counts = (
        df[selected_cat]
        .astype("string")
        .fillna("Missing")
        .value_counts()
        .head(15)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        x=category_counts.values,
        y=category_counts.index,
        ax=ax
    )

    ax.set_title(f"Distribution of {selected_cat}")
    ax.set_xlabel("Count")

    st.pyplot(fig)
    plt.close(fig)

# -----------------------------------------
# CORRELATION ANALYSIS
# -----------------------------------------

st.markdown("---")
st.subheader("7. Correlation Analysis")

if len(numeric_cols) >= 2:

    correlation = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Numerical Feature Correlation")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.info("Not enough numerical columns for correlation analysis.")

# -----------------------------------------
# DELIVERY TIME ANALYSIS
# -----------------------------------------

st.markdown("---")
st.subheader("8. Delivery Time Analysis")

if "delivery_time_min" in df.columns:

    delivery = df["delivery_time_min"].dropna()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Average Delivery",
        f"{delivery.mean():.2f} min"
    )

    col2.metric(
        "Median Delivery",
        f"{delivery.median():.2f} min"
    )

    col3.metric(
        "Minimum Delivery",
        f"{delivery.min():.2f} min"
    )

    col4.metric(
        "Maximum Delivery",
        f"{delivery.max():.2f} min"
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    sns.histplot(
        delivery,
        kde=True,
        bins=30,
        ax=ax
    )

    ax.set_title("Food Delivery Time Distribution")
    ax.set_xlabel("Delivery Time (Minutes)")

    st.pyplot(fig)
    plt.close(fig)

else:
    st.warning(
        "delivery_time_min column was not found."
    )

# -----------------------------------------
# END
# -----------------------------------------

st.markdown("---")

st.success(
    "Exploratory Data Analysis completed successfully."
)
