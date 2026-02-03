# ============================================
# IRIS FLOWER CLASSIFICATION USING LOGISTIC REGRESSION
# ============================================

# Step 1: Import Required Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load Iris Dataset
iris = load_iris()

X = iris.data        # Input Features (Sepal & Petal measurements)
y = iris.target      # Output Labels (Species)

# Convert into DataFrame for better understanding
df = pd.DataFrame(X, columns=iris.feature_names)
df["Species"] = y

print("\n----- Iris Dataset Preview -----\n")
print(df.head())

# Step 3: Split Dataset into Training and Testing Sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))

# Step 4: Train Logistic Regression Model

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# Step 5: Predict on Test Data

y_pred = model.predict(X_test)

print("\n----- Predictions Completed -----")

# Step 6: Evaluate Model Performance

accuracy = accuracy_score(y_test, y_pred)

print("\n----- Model Evaluation -----")
print("Accuracy:", accuracy)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 7: Data Visualization (Scatter Plot)

plt.scatter(df["sepal length (cm)"], df["petal length (cm)"])
plt.title("Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.show()

# Step 8: Predict Species for a New Flower

new_flower = [[5.1, 3.5, 1.4, 0.2]]  # Example measurements
predicted_species = model.predict(new_flower)

print("\n----- New Flower Prediction -----")
print("Flower Measurements:", new_flower)

# Convert prediction to species name
species_names = iris.target_names
print("Predicted Species:", species_names[predicted_species[0]])
