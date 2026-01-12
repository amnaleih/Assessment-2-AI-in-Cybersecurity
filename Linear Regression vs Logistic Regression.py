# Machine Learning Comparison: Linear vs Logistic Regression
# Generates synthetic data, trains models, and outputs metrics and graphs

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import matplotlib.pyplot as plt

# ----- 1. Generate synthetic dataset -----
np.random.seed(42)
n = 500

age = np.random.randint(18, 65, n)
income = np.random.randint(2000, 20000, n)
marketing = np.random.randint(0, 20, n)
loyalty = np.random.randint(1, 10, n)

# Continuous output (for Linear Regression)
spending_score = (
    0.02 * income
    + 2.0 * marketing
    + 4.0 * loyalty
    - 0.3 * age
    + np.random.normal(0, 100, n)
)

# Binary output (for Logistic Regression)
logit = -5 + 0.0004*income + 0.3*marketing + 0.4*loyalty - 0.02*age
prob_purchase = 1 / (1 + np.exp(-logit))
purchase = (prob_purchase > 0.5).astype(int)

# Build dataframe
df = pd.DataFrame({
    "Age": age,
    "Income": income,
    "Marketing": marketing,
    "Loyalty": loyalty,
    "SpendingScore": spending_score,
    "Purchase": purchase
})

# ----- 2. Linear Regression -----
X = df[["Age","Income","Marketing","Loyalty"]]
y_lin = df["SpendingScore"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_lin, test_size=0.3, random_state=42
)

lin_model = LinearRegression()
lin_model.fit(X_train, y_train)

lin_pred = lin_model.predict(X_test)

mse = mean_squared_error(y_test, lin_pred)
r2 = r2_score(y_test, lin_pred)

print("Linear Regression Results")
print("MSE:", mse)
print("R²:", r2)

# Plot: Actual vs Predicted Spending Score
plt.figure()
plt.scatter(y_test, lin_pred)
plt.xlabel("Actual Spending Score")
plt.ylabel("Predicted Spending Score")
plt.title("Linear Regression: Actual vs Predicted Spending Score")
plt.show()

# ----- 3. Logistic Regression -----
y_log = df["Purchase"]

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y_log, test_size=0.3, random_state=42
)

log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train2, y_train2)

log_pred = log_model.predict(X_test2)

accuracy = accuracy_score(y_test2, log_pred)
precision = precision_score(y_test2, log_pred)
recall = recall_score(y_test2, log_pred)
f1 = f1_score(y_test2, log_pred)

print("\nLogistic Regression Results")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Plot: Logistic Regression Metrics
plt.figure()
plt.bar(
    ["Accuracy","Precision","Recall","F1"],
    [accuracy, precision, recall, f1]
)
plt.title("Logistic Regression Performance Metrics")
plt.ylabel("Score")
plt.show()
