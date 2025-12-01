from flask import Flask, render_template_string, request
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
import io
import base64

app = Flask(__name__)

# Load and preprocess the dataset
try:
    df = pd.read_csv("student_performance_dataset.csv")
except Exception as e:
    print("Failed to load dataset:", e)
    df = pd.DataFrame()

# Model building and evaluation
if not df.empty:
    features = ["Attendance", "Assignment1", "Assignment2", "InternalMarks"]
    X = df[features]
    y_reg = df["FinalMarks"]
    y_clf = df["Pass"]

    # Regression
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg_model = LinearRegression()
    reg_model.fit(X_train_reg, y_train_reg)
    y_pred_reg = reg_model.predict(X_test_reg)
    rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    mae = mean_absolute_error(y_test_reg, y_pred_reg)
    r2 = r2_score(y_test_reg, y_pred_reg)

    # Classification
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)
    clf_model = DecisionTreeClassifier(random_state=42)
    clf_model.fit(X_train_clf, y_train_clf)
    y_pred_clf = clf_model.predict(X_test_clf)

    accuracy = accuracy_score(y_test_clf, y_pred_clf)
    precision = precision_score(y_test_clf, y_pred_clf, zero_division=0)
    recall = recall_score(y_test_clf, y_pred_clf, zero_division=0)

    classification_scores = [round(accuracy, 2), round(precision, 2), round(recall, 2)]
    while len(classification_scores) < 3:
        classification_scores.append(0.0)

    # Confusion matrix
    cm = confusion_matrix(y_test_clf, y_pred_clf, labels=[0, 1])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"], ax=ax)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
else:
    rmse = mae = r2 = 0
    classification_scores = [0.0, 0.0, 0.0]
    image_base64 = ""

# Manual pass/fail prediction
@app.route('/', methods=['GET', 'POST'])
def dashboard():
    pass_fail_prediction = ""
    if request.method == 'POST':
        # Get the user input for prediction
        attendance = float(request.form['attendance'])
        assignment1 = float(request.form['assignment1'])
        assignment2 = float(request.form['assignment2'])
        internal_marks = float(request.form['internal_marks'])

        # Prepare input data for prediction
        input_data = np.array([[attendance, assignment1, assignment2, internal_marks]])
        predicted_class = clf_model.predict(input_data)

        pass_fail_prediction = "Pass" if predicted_class[0] == 1 else "Fail"

    template = '''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Student Performance Dashboard</title>
        <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap" rel="stylesheet">
        <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/5.15.3/css/all.min.css" rel="stylesheet">
        <style>
            body {
                font-family: 'Poppins', sans-serif;
                background: linear-gradient(to right, #4e73df, #1cc88a);
                color: white;
                margin: 0;
                padding: 0;
            }

            .container {
                width: 90%;
                max-width: 1200px;
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                margin: 50px auto;
            }

            .header {
                text-align: center;
                width: 100%;
                margin-bottom: 30px;
                color: #fff;
                font-size: 36px;
                font-weight: 600;
            }

            .card {
                background: white;
                padding: 20px;
                margin: 15px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                flex: 1;
                min-width: 280px;
                color: #333;
            }

            .card h2 {
                font-weight: 600;
                color: #4e73df;
            }

            .metric {
                font-size: 22px;
                margin-bottom: 15px;
                font-weight: 600;
            }

            .form-container {
                background: white;
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                flex: 1;
                min-width: 300px;
                margin-top: 30px;
            }

            .form-container h2 {
                color: #4e73df;
            }

            input, button {
                padding: 10px;
                margin-bottom: 10px;
                width: 100%;
                border-radius: 5px;
                border: 1px solid #ccc;
                font-size: 16px;
                margin-top: 10px;
            }

            button {
                background-color: #1cc88a;
                color: white;
                cursor: pointer;
                border: none;
                transition: background-color 0.3s;
            }

            button:hover {
                background-color: #17a673;
            }

            .card:hover {
                box-shadow: 0 6px 12px rgba(0, 0, 0, 0.2);
                transform: translateY(-5px);
                transition: all 0.3s ease-in-out;
            }

            .confusion-matrix {
                margin-top: 30px;
            }

            .metric h3 {
                font-size: 24px;
                color: #4e73df;
            }

            .prediction-result {
                margin-top: 20px;
                font-size: 24px;
                font-weight: bold;
                color: #1cc88a;
            }

            img {
                width: 100%;
                height: auto;
                border-radius: 8px;
                margin-top: 20px;
            }
        </style>
    </head>
    <body>

        <div class="header">
            <h1>Student Performance Dashboard</h1>
        </div>

        <div class="container">
            <!-- Metrics Section -->
            <div class="card">
                <h2>🔢 Regression Results</h2>
                <div class="metric">RMSE: {{ rmse }}</div>
                <div class="metric">MAE: {{ mae }}</div>
                <div class="metric">R² Score: {{ r2 }}</div>
            </div>

            <div class="card">
                <h2>✅ Classification Results</h2>
                <div class="metric">Accuracy: {{ classification_scores[0] }}</div>
                <div class="metric">Precision: {{ classification_scores[1] }}</div>
                <div class="metric">Recall: {{ classification_scores[2] }}</div>
            </div>

            <!-- Prediction Section -->
            <div class="form-container">
                <h2>🔮 Predict Pass/Fail</h2>
                <form method="POST">
                    <label for="attendance">Attendance:</label>
                    <input type="number" name="attendance" step="0.01" required>
                    <label for="assignment1">Assignment 1 Marks:</label>
                    <input type="number" name="assignment1" required>
                    <label for="assignment2">Assignment 2 Marks:</label>
                    <input type="number" name="assignment2" required>
                    <label for="internal_marks">Internal Marks:</label>
                    <input type="number" name="internal_marks" required>
                    <button type="submit">Predict</button>
                </form>
                {% if pass_fail_prediction %}
                    <div class="prediction-result">
                        Prediction: {{ pass_fail_prediction }}
                    </div>
                {% endif %}
            </div>
        </div>

        <div class="container">
            <div class="card confusion-matrix">
                <h2>📌 Confusion Matrix</h2>
                {% if image_base64 %}
                    <img src="data:image/png;base64,{{ image_base64 }}" alt="Confusion Matrix">
                {% else %}
                    <p>No data to display confusion matrix.</p>
                {% endif %}
            </div>
        </div>

    </body>
    </html>
    '''
    
    return render_template_string(template, rmse=round(rmse, 2), mae=round(mae, 2), r2=round(r2, 2),
                                  classification_scores=classification_scores, image_base64=image_base64, 
                                  pass_fail_prediction=pass_fail_prediction)

if __name__ == '__main__':
    app.run(debug=True, port=5026)
