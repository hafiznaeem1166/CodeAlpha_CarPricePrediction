# Car Price Prediction with Machine Learning

## Overview
An end-to-end regression pipeline built to predict used car selling prices based on vehicle age, showroom price, kilometers driven, fuel type, seller type, and transmission. Completed as part of my Data Science Internship at **CodeAlpha**.

## Tech Stack
- **Python 3.x**
- **Pandas & NumPy** (Data preprocessing & feature engineering)
- **Scikit-Learn** (Gradient Boosting Regressor & regression metrics)
- **Matplotlib & Seaborn** (Actual vs. predicted price visualization)

## Project Workflow
1. Cleaned raw vehicle records and engineered the `Car_Age` feature from the manufacturing year.
2. Encoded categorical attributes (`Fuel_Type`, `Seller_Type`, `Transmission`) using one-hot encoding.
3. Trained a `GradientBoostingRegressor` model on an 80/20 train-test split.
4. Evaluated model performance using **R² Score**, **MAE**, and **RMSE**, and generated a prediction scatter plot (`car_price_predictions.png`).

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python car_price_prediction.py
```
