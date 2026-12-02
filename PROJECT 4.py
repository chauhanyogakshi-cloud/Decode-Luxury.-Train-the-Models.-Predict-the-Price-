# ==========================================
# PROJECT 4: LUXURY CAR PRICE PREDICTION
# ==========================================

# IMPORT LIBRARIES

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# STREAMLIT SETUP
# ==========================================

st.set_page_config(
    page_title="Luxury Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)

st.title("Luxury Car Price Prediction")
st.write("Predict luxury car prices using Machine Learning.")


# ==========================================
# DATASET GENERATION
# ==========================================

np.random.seed(42)

brands = ["Tesla", "BMW", "Mercedes-Benz", "Porsche"]

brand_code = {
    "Tesla": 1,
    "BMW": 2,
    "Mercedes-Benz": 3,
    "Porsche": 4
}

base_price = {
    "Tesla": 8000000,
    "BMW": 7500000,
    "Mercedes-Benz": 8500000,
    "Porsche": 12000000
}

data = []

for i in range(200):

    brand = np.random.choice(brands)

    age = int(np.random.randint(0, 15))
    km = int(np.random.randint(1000, 150000))
    owners = int(np.random.randint(1, 5))

    engine = int(np.random.randint(1500, 4000))
    horsepower = int(np.random.randint(250, 600))

    price = (
        int(base_price[brand])
        - age * 450000
        - km * 5
        - (owners - 1) * 300000
        + engine * 300
        + horsepower * 2500
        + int(np.random.randint(-500000, 500000))
    )

    price = int(price)

    if price < 1000000:
        price = 1000000

    data.append([
        brand_code[brand],
        age,
        km,
        owners,
        engine,
        horsepower,
        price
    ])


# ==========================================
# DATAFRAME CREATION
# ==========================================

df = pd.DataFrame(data, columns=[
    "BrandCode",
    "CarAge",
    "Kilometers",
    "Owners",
    "EngineCC",
    "Horsepower",
    "Price"
])


# ==========================================
# DATA CLEANING
# ==========================================

st.subheader("Dataset")

st.dataframe(df)

st.write("Dataset Shape:", df.shape)


df.drop_duplicates(inplace=True)
df.dropna(inplace=True)

st.write("Cleaned Dataset Shape:", df.shape)


# ==========================================
# EXPLORATORY DATA ANALYSIS
# ==========================================

st.subheader("Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:

    fig1, ax1 = plt.subplots()

    ax1.scatter(df["CarAge"], df["Price"])

    ax1.set_xlabel("Car Age")
    ax1.set_ylabel("Price")
    ax1.set_title("Car Age vs Price")

    st.pyplot(fig1)


with col2:

    fig2, ax2 = plt.subplots()

    ax2.scatter(df["Kilometers"], df["Price"])

    ax2.set_xlabel("Kilometers")
    ax2.set_ylabel("Price")
    ax2.set_title("Kilometers vs Price")

    st.pyplot(fig2)


# ==========================================
# FEATURE SELECTION
# ==========================================

X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# MODEL TRAINING
# ==========================================

st.subheader("Model Training")

models = {

    "Ridge": (
        Ridge(),
        {"model__alpha": [0.1, 1, 10, 100]}
    ),

    "Lasso": (
        Lasso(max_iter=10000),
        {"model__alpha": [0.1, 1, 10, 100]}
    ),

    "ElasticNet": (
        ElasticNet(max_iter=10000),
        {
            "model__alpha": [0.1, 1, 10],
            "model__l1_ratio": [0.2, 0.5, 0.8]
        }
    )
}

best_models = {}
results = []

for name, (model, params) in models.items():

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    grid = GridSearchCV(
        pipeline,
        params,
        cv=5,
        scoring="r2"
    )

    grid.fit(X_train, y_train)

    best_models[name] = grid.best_estimator_

    y_pred = grid.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    results.append([
        name,
        mae,
        mse,
        rmse,
        r2
    ])

    st.write(name, "Best Parameters:", grid.best_params_)


# ==========================================
# MODEL EVALUATION
# ==========================================

st.subheader("Model Performance")

results_df = pd.DataFrame(
    results,
    columns=["Model", "MAE", "MSE", "RMSE", "R2 Score"]
)

st.dataframe(results_df)

best_model_name = max(
    results,
    key=lambda x: x[4]
)[0]

best_model = best_models[best_model_name]

st.success("Best Model: " + best_model_name)


# ==========================================
# ACTUAL VS PREDICTED GRAPH
# ==========================================

st.subheader("Actual vs Predicted Prices")

predictions = best_model.predict(X_test)

fig3, ax3 = plt.subplots()

ax3.scatter(y_test, predictions)

ax3.set_xlabel("Actual Price")
ax3.set_ylabel("Predicted Price")
ax3.set_title("Actual vs Predicted")

st.pyplot(fig3)


# ==========================================
# USER INPUT AND PRICE PREDICTION
# ==========================================

st.subheader("Predict Your Luxury Car Price")

col1, col2 = st.columns(2)

with col1:

    selected_brand = st.selectbox(
        "Select Car Brand",
        brands
    )

    car_age = st.slider(
        "Car Age",
        0, 15, 5
    )

    kilometers = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=300000,
        value=50000
    )


with col2:

    owners = st.selectbox(
        "Number of Owners",
        [1, 2, 3, 4]
    )

    engine_cc = st.slider(
        "Engine Capacity (CC)",
        1500, 4000, 2000
    )

    horsepower = st.slider(
        "Horsepower",
        250, 600, 350
    )


if st.button("Predict Car Price"):

    user_data = pd.DataFrame(
        [[
            brand_code[selected_brand],
            car_age,
            kilometers,
            owners,
            engine_cc,
            horsepower
        ]],
        columns=[
            "BrandCode",
            "CarAge",
            "Kilometers",
            "Owners",
            "EngineCC",
            "Horsepower"
        ]
    )

    predicted_price = best_model.predict(user_data)[0]

    st.success(
        f"Estimated Car Price: ₹{predicted_price:,.2f}"
    )

    st.write("Selected Brand:", selected_brand)
    st.write("Model Used:", best_model_name)


# ==========================================
# PROJECT END
# ==========================================

st.write("---")
st.write("Luxury Car Price Prediction using Machine Learning")
