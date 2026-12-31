<div align="center">

# 🍔 Food Delivery Time Prediction 🛵

### ⏱️ *How long will your food take? Machine Learning has the answer.*

**[🚀 LIVE DEMO](https://sccitecchabhi-food-delivery-pred-food-delivery-streamapp-hjbtmf.streamlit.app/)** &nbsp;•&nbsp; **[📄 Solution Report](Food_Delivery_stream/Report/Food_Delivery_Solution_Report.pdf)** &nbsp;•&nbsp; **[🎯 Business Problem](Food_Delivery_stream/Report/Business_Problem_Statement.pdf)**

| 📦 Orders Modelled | 🤖 Models Compared | 🎯 Best R² | ⏱️ Avg Error |
|:---:|:---:|:---:|:---:|
| **9,819** | **5** | **0.924** | **2.73 min** |

</div>

---

## 🌟 Overview

An **end-to-end Machine Learning project** that predicts food delivery time in minutes, from messy raw data to a live web app.

> [!IMPORTANT]
> **Business problem:** wrong delivery estimates lead to complaints, lost trust and lost orders. The goal is to give customers a reliable estimate.

## 🔄 Project Workflow

```mermaid
flowchart LR
    A[📥 Raw Data] --> B[🧹 Cleaning] --> C[🔍 EDA] --> D[🛠️ Features] --> E[🤖 Models] --> F[🏆 Evaluation] --> G[🚀 Deployment]
```

## 📊 Dataset

**10,150 rows × 19 columns** of delivery data from Bengaluru, Delhi, Hyderabad, Mumbai and Pune.

| 🧾 Order | 🍽️ Restaurant | 🛵 Partner | 🌦️ Conditions |
|---|---|---|---|
| Time, items, value | Location, cuisine, rating | Vehicle, experience | Weather, traffic, city |

<details>
<summary><b>🧹 Data Cleaning (click to expand)</b></summary>

- Removed 150 duplicate rows
- Fixed mixed date formats and inconsistent text
- Treated zero coordinates and negative item counts as invalid
- Filled missing values using the mode and group-wise medians
- Removed delivery times above 90 minutes (maximum was 365)

</details>

<details>
<summary><b>🛠️ Feature Engineering (click to expand)</b></summary>

- `distance_km`: Haversine distance between restaurant and customer
- `preparation_time`: pickup time minus order time
- `order_hour`, `order_day`: taken from the order time

</details>

## 🔍 Key Insights

| Factor | What the data shows |
|---|---|
| 📍 **Distance** | Strongest numeric factor (correlation 0.67) |
| 🚦 **Traffic** | Jam: 52.7 min vs low traffic: 37.3 min |
| 🌧️ **Weather** | Storm: 50.2 min vs clear: 43.4 min |
| 🛵 **Vehicle** | Bicycle: 55.5 min vs motorcycle: 42.2 min |
| 🕗 **Peak hours** | Lunch and dinner are slowest |

## 🏆 Model Leaderboard

| Rank | Model | MAE | RMSE | R² |
|:---:|---|:---:|:---:|:---:|
| 🥇 | **Tuned Gradient Boosting** | **2.73** | **3.73** | **0.924** |
| 🥈 | Gradient Boosting | 2.87 | 3.90 | 0.917 |
| 🥉 | Tuned Random Forest | 3.15 | 4.32 | 0.898 |
| 4 | Random Forest | 3.20 | 4.37 | 0.896 |
| 5 | Linear Regression | 3.58 | 4.90 | 0.869 |

> [!NOTE]
> The app serves Linear Regression and both Gradient Boosting models. Random Forest files were too large.

## 📁 Project Structure

```
📦 Food_delivery_prediction
 ┣ 📂 Algorithms              → model building notebook
 ┣ 📂 Food_Delivery_stream    → Streamlit app
 ┃ ┣ 📂 Report                → project reports
 ┃ ┣ 📂 models                → saved models
 ┃ ┣ 📂 pages                 → Introduction, EDA, Prediction
 ┃ ┗ 📜 app.py
 ┣ 📂 Raw Data                → original dataset
 ┣ 📂 cleaned Data and EDA    → EDA notebook and clean data
 ┗ 📜 requirements.txt
```

## ⚙️ Run Locally

```bash
git clone https://github.com/sccitecchabhi/Food_delivery_prediction.git
cd Food_delivery_prediction
pip install -r requirements.txt
streamlit run Food_Delivery_stream/app.py
```

## 🧰 Tech Stack

`Python` `Pandas` `NumPy` `Matplotlib` `Seaborn` `Scikit-learn` `Joblib` `Streamlit`

## 💡 Business Recommendations

> [!TIP]
> - Show traffic-aware delivery estimates
> - Add delivery partners during lunch and dinner peaks
> - Set preparation time targets for restaurants
> - Use bicycles only for short trips
> - Add a time buffer in bad weather

---

<div align="center">

⭐ **If you like this project, give it a star!** ⭐

</div>
