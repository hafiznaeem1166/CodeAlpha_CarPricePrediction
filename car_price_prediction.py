import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("car_data.csv")

print("Initial Shape:", df.shape)
print(df.head())

# Feature engineering: calculate car age from current year
current_year = 2026
if 'Year' in df.columns:
    df['Car_Age'] = current_year - df['Year']
    df.drop('Year', axis=1, inplace=True)

# Drop high-cardinality car name column if present
if 'Car_Name' in df.columns:
    df.drop('Car_Name', axis=1, inplace=True)

# Encode categorical variables (Fuel_Type, Selling_type, Transmission)
df_encoded = pd.get_dummies(df, drop_first=True)

# Define features and target
target_col = 'Selling_Price' if 'Selling_Price' in df_encoded.columns else df_encoded.columns[-1]
X = df_encoded.drop(target_col, axis=1)
y = df_encoded[target_col]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Gradient Boosting Regressor
model = GradientBoostingRegressor(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)

# Predict & evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print("\nModel Evaluation Metrics:")
print(f"MAE:  {mae:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R2 Score: {r2:.4f}")

# Actual vs Predicted plot
plt.figure(figsize=(7, 5))
plt.scatter(y_test, preds, alpha=0.7, color='teal')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Car Prices")
plt.tight_layout()
plt.savefig("car_price_predictions.png")
plt.close()
