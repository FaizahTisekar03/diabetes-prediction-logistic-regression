# Diabetes Prediction Using Logistic Regression

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load the dataset
df = pd.read_csv("diabetes.csv")

# Separate features and target
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Test the model
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# New patient data
patient_data = pd.DataFrame({
    "Pregnancies": [2],
    "Glucose": [120],
    "BloodPressure": [70],
    "SkinThickness": [20],
    "Insulin": [80],
    "BMI": [25.5],
    "DiabetesPedigreeFunction": [0.4],
    "Age": [35]
})

# Predict
prediction = model.predict(patient_data)

# Display Output
print("=" * 45)
print("      Diabetes Prediction System")
print("=" * 45)

print(f"\nModel Accuracy : {accuracy * 100:.2f}%")

print("\n----- Patient Details -----")
print(f"Pregnancies                : {patient_data['Pregnancies'][0]}")
print(f"Glucose                    : {patient_data['Glucose'][0]}")
print(f"Blood Pressure             : {patient_data['BloodPressure'][0]}")
print(f"Skin Thickness             : {patient_data['SkinThickness'][0]}")
print(f"Insulin                    : {patient_data['Insulin'][0]}")
print(f"BMI                        : {patient_data['BMI'][0]}")
print(f"Diabetes Pedigree Function : {patient_data['DiabetesPedigreeFunction'][0]}")
print(f"Age                        : {patient_data['Age'][0]}")

print("\n----- Prediction Result -----")

if prediction[0] == 1:
    print("Prediction : Diabetic")
else:
    print("Prediction : Not Diabetic")

print("=" * 45)


