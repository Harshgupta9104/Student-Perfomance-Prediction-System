import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Check if the CSV file exists and is not empty
file_path = "student_performance_dataset.csv"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"Error: The file '{file_path}' was not found in the current directory.")
if os.path.getsize(file_path) == 0:
    raise ValueError(f"Error: The file '{file_path}' is empty.")

# Load dataset
df = pd.read_csv(file_path)

# Check if the required columns exist in the dataset
required_columns = ["Attendance", "Assignment1", "Assignment2", "InternalMarks", "FinalMarks", "Pass"]
if not all(col in df.columns for col in required_columns):
    raise ValueError(f"Error: The dataset must contain the following columns: {', '.join(required_columns)}")

# Define features and targets
features = ["Attendance", "Assignment1", "Assignment2", "InternalMarks"]
X = df[features]
y_reg = df["FinalMarks"]     # Regression target
y_clf = df["Pass"]           # Classification target

# -------- Regression Model (Linear Regression) --------
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)
y_pred_reg = reg_model.predict(X_test_reg)

print("\n🔢 Regression Results:")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)):.2f}")
print(f"MAE: {mean_absolute_error(y_test_reg, y_pred_reg):.2f}")
print(f"R² Score: {r2_score(y_test_reg, y_pred_reg):.3f}")

# -------- Classification Model (Decision Tree) --------
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

clf_model = DecisionTreeClassifier(random_state=42)
clf_model.fit(X_train_clf, y_train_clf)
y_pred_clf = clf_model.predict(X_test_clf)

print("\n✅ Classification Results:")
print(f"Accuracy: {accuracy_score(y_test_clf, y_pred_clf):.2f}")
print(f"Precision: {precision_score(y_test_clf, y_pred_clf):.2f}")
print(f"Recall: {recall_score(y_test_clf, y_pred_clf):.2f}")

# Confusion matrix
cm = confusion_matrix(y_test_clf, y_pred_clf)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()
