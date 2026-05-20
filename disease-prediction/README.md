# 🩸❤️ Disease Prediction — Diabetes & Heart Disease

Classical machine learning models to predict **diabetes risk** and **heart disease** using patient clinical data.

## Models

| Disease | Algorithm | Dataset | Accuracy |
|---------|-----------|---------|----------|
| Diabetes | Logistic Regression | PIMA Indians Diabetes | ~77% |
| Heart Disease | Support Vector Classifier (SVC) | Cleveland Heart Disease (UCI) | ~82% |

## Files

```
disease-prediction/
├── diabetes_heart_app.py    # Original Streamlit multi-disease app
└── saved-models/
    ├── diabetes_model.sav   # Trained Logistic Regression (~27KB)
    └── heart_model.sav      # Trained SVC (~1KB)
```

## Run Standalone (Streamlit)

```bash
pip install streamlit streamlit-option-menu scikit-learn
streamlit run diabetes_heart_app.py
```

## Diabetes — Input Features

| Feature | Description |
|---------|-------------|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration (mg/dL) |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skin fold thickness (mm) |
| Insulin | 2-hour serum insulin (μU/mL) |
| BMI | Body mass index (kg/m²) |
| DiabetesPedigreeFunction | Genetic diabetes likelihood |
| Age | Age in years |

## Heart Disease — Input Features

13 features from the Cleveland Heart Disease dataset including age, sex, chest pain type, resting blood pressure, serum cholesterol, ECG results, max heart rate, exercise-induced angina, and more.

## Usage via Hub API

```bash
curl -X POST http://localhost:8000/diabetes/predict \
  -F "Pregnancies=2" -F "Glucose=120" -F "BloodPressure=70" \
  -F "SkinThickness=20" -F "Insulin=80" -F "BMI=25.0" \
  -F "DiabetesPedigreeFunction=0.5" -F "Age=35"
```
