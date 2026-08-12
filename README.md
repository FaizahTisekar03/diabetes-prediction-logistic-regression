# 🩺 Diabetes Prediction Using Logistic Regression

A simple Machine Learning project that predicts whether a patient is likely to have diabetes using **Logistic Regression**. The project also includes an interactive **Streamlit web interface** where users can enter patient information and receive a prediction.

## 📌 Project Overview

The model is trained using the `diabetes.csv` dataset and uses patient health-related features such as glucose level, BMI, age, blood pressure, and insulin.

The project includes:

* Logistic Regression machine learning model
* Train-test data splitting
* Model accuracy calculation
* Patient data input
* Diabetes prediction
* Interactive Streamlit web interface

## 🧠 Technologies Used

* Python
* Pandas
* Scikit-learn
* Streamlit

## 📊 Features Used

The model uses the following patient information:

* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

**Target:** `Outcome`

* `0` → Not Diabetic
* `1` → Diabetic

## 📁 Project Structure

```text
Diabetes-Prediction/
│
├── app.py
├── diabetes.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Diabetes-Prediction.git
```

Move into the project folder:

```bash
cd Diabetes-Prediction
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Streamlit Application

Run the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

1. The diabetes dataset is loaded using Pandas.
2. Features and target values are separated.
3. The dataset is divided into training and testing data.
4. A Logistic Regression model is trained.
5. The model is evaluated using accuracy.
6. The user enters patient information through the Streamlit interface.
7. The trained model predicts the diabetes outcome.
8. The prediction result is displayed on the web interface.

## ⚠️ Disclaimer

This project is created for **educational and machine learning practice purposes**. The prediction should not be considered a medical diagnosis or a replacement for professional medical advice.

## 👨‍💻 Project

**Diabetes Prediction using Logistic Regression**

Machine Learning Project | Python | Streamlit | Scikit-learn
