# 🔥 Calorie Burn Predictor

An XGBoost regression model that predicts calories burned during exercise based on biometric and activity data.

## Model

| Property | Value |
|----------|-------|
| Algorithm | XGBoost Regressor |
| File | `calorie_model.sav` (~436KB) |
| Task | Regression (predict kcal) |

## Files

```
calorie-prediction/
├── README.md
├── calorie_api.py     # Standalone FastAPI endpoint
└── calorie_model.sav  # Trained XGBoost model
```

## Input Features

| Feature | Type | Description |
|---------|------|-------------|
| Gender | 0/1 | 0 = Female, 1 = Male |
| Age | float | Age in years |
| Height | float | Height in cm |
| Weight | float | Weight in kg |
| Duration | float | Exercise duration in minutes |
| Heart_Rate | float | Heart rate in bpm |
| Body_Temp | float | Body temperature in °C |

## Run Standalone API

```bash
pip install fastapi uvicorn xgboost scikit-learn
cd calorie-prediction
uvicorn calorie_api:app --reload --port 8001
```

### Example Request

```bash
curl -X POST http://localhost:8001/calories_prediction \
  -H "Content-Type: application/json" \
  -d '{"Gender":1,"Age":28,"Height":175,"Weight":70,"Duration":45,"Heart_Rate":120,"Body_Temp":37.5}'
# Returns: 230.3
```

## Usage via Hub API

```bash
curl -X POST http://localhost:8000/calorie/predict \
  -F "Gender=1" -F "Age=28" -F "Height=175" -F "Weight=70" \
  -F "Duration=45" -F "Heart_Rate=120" -F "Body_Temp=37.5"
# Returns: {"calories": 230.3}
```
