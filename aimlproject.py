# ============================================
# HOUSE PRICE PREDICTION USING LINEAR REGRESSION
# ============================================

# Step 1: Import Required Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 2: Create a Sample Housing Dataset
# Features: Size (sq ft), Bedrooms
# Target: Price

data = {
    "Size": [1000, 1200, 1500, 1800, 2000, 2300, 2500, 3000],
    "Bedrooms": [2, 2, 3, 3, 4, 4, 5, 5],
    "Price": [200000, 220000, 250000, 280000, 300000, 350000, 400000, 500000]
}

df = pd.DataFrame(data)

print("\n----- Housing Dataset -----\n")
print(df)

# Step 3: Select Features (X) and Target (y)

X = df[["Size", "Bedrooms"]]   # Input Features
y = df["Price"]               # Output Target

# Step 4: Split Dataset into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))

# Step 5: Train Linear Regression Model

model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 6: Predict House Prices on Test Data

y_pred = model.predict(X_test)

print("\n----- Predictions on Test Data -----\n")
print("Actual Prices:   ", list(y_test))
print("Predicted Prices:", list(y_pred))

# Step 7: Evaluate Model Performance

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n----- Model Evaluation -----")
print("Mean Squared Error (MSE):", mse)
print("R² Score:", r2)

# Step 8: Visualization (Actual vs Predicted)

plt.scatter(y_test, y_pred)
plt.title("Actual Price vs Predicted Price")
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.show()

# Step 9: Predict Price for a New House

new_house = [[2100, 4]]  # Size=2100 sq ft, Bedrooms=4
predicted_price = model.predict(new_house)

print("\n----- New House Price Prediction -----")
print("House Details: Size = 2100 sq ft, Bedrooms = 4")
print("Predicted Price =", predicted_price[0])
