# Disease Prediction System

A machine-learning based disease prediction web application developed for the **Elements of AI & ML** course.

## Overview
The application trains multiple classification models on symptom data and predicts possible diseases from symptoms selected by the user. A Flask backend provides the prediction API and serves the web interface.

## Machine Learning Models
- Decision Tree
- Random Forest
- Gradient Boosting
- Gaussian Naive Bayes
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Logistic Regression

The application also combines model probability outputs to produce an ensemble ranking of possible diseases.

## Project Structure
```text
Disease-Prediction-System/
├── app.py
├── Training.csv
├── Testing.csv
├── requirements.txt
└── static/
    └── index.html
```

## How to Run
1. Install the dependencies:
```bash
pip install -r requirements.txt
```

2. Start the application:
```bash
python app.py
```

3. Open `http://localhost:5000` in a browser.

## Features
- Symptom-based disease prediction
- Seven classification algorithms
- Model accuracy comparison
- Ensemble prediction with confidence scores
- Random Forest feature-importance display
- Browser-based user interface

## Dataset
The repository includes the `Training.csv` and `Testing.csv` files used by the project.

## Course
Elements of AI & ML - Semester 2

## Disclaimer
This is an academic project and is not intended for medical diagnosis or treatment decisions.
