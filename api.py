from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib


# ==========================================
# 1. Configuration
# ==========================================

MODEL_PATH = "model/disease_model.pkl"


# ==========================================
# 2. Load trained model
# ==========================================

try:
    model = joblib.load(MODEL_PATH)
    print("Disease prediction model loaded successfully! ✅")

except Exception as error:
    print(f"Failed to load model: {error}")
    model = None


# ==========================================
# 3. Create FastAPI application
# ==========================================

app = FastAPI(
    title="Disease Prediction API",
    description=(
        "Machine Learning API for predicting diseases "
        "based on provided symptoms."
    ),
    version="1.0.0"
)


# ==========================================
# 4. Request schema
# ==========================================

class PredictionRequest(BaseModel):
    symptoms: list[str] = Field(
        ...,
        min_length=1,
        description="List of symptoms provided by the user."
    )


# ==========================================
# 5. Helper functions
# ==========================================

def clean_column_name(column: str) -> str:
    """
    Convert a symptom into the same format
    used during model training.
    """

    return (
        column
        .strip()
        .replace(" ", "_")
        .replace(".", "")
    )


def get_model_symptoms() -> list[str]:
    """
    Return the symptoms/features expected by the model.
    """

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    return list(model.feature_names_in_)


# ==========================================
# 6. Root endpoint
# ==========================================

@app.get("/")
def root():
    return {
        "success": True,
        "message": "Disease Prediction API is running! 🚀",
        "status": "online"
    }


# ==========================================
# 7. Health check
# ==========================================

@app.get("/health")
def health_check():

    if model is None:
        return {
            "success": False,
            "status": "unhealthy",
            "model": "not loaded"
        }

    return {
        "success": True,
        "status": "healthy",
        "model": "loaded"
    }


# ==========================================
# 8. Get available symptoms
# ==========================================

@app.get("/symptoms")
def get_symptoms():

    symptoms = get_model_symptoms()

    return {
        "success": True,
        "count": len(symptoms),
        "symptoms": symptoms
    }


# ==========================================
# 9. Predict disease
# ==========================================

@app.post("/predict")
def predict_disease(request: PredictionRequest):

    symptoms = get_model_symptoms()

    # --------------------------------------
    # Clean and normalize symptoms
    # --------------------------------------

    cleaned_symptoms = [
        clean_column_name(symptom)
        for symptom in request.symptoms
    ]

    # --------------------------------------
    # Remove duplicate symptoms
    # --------------------------------------

    cleaned_symptoms = list(
        dict.fromkeys(cleaned_symptoms)
    )

    # --------------------------------------
    # Separate valid and invalid symptoms
    # --------------------------------------

    valid_symptoms = [
        symptom
        for symptom in cleaned_symptoms
        if symptom in symptoms
    ]

    invalid_symptoms = [
        symptom
        for symptom in cleaned_symptoms
        if symptom not in symptoms
    ]

    # --------------------------------------
    # Make sure at least one valid symptom
    # was provided
    # --------------------------------------

    if not valid_symptoms:

        raise HTTPException(
            status_code=400,
            detail={
                "message": "No valid symptoms were provided.",
                "invalid_symptoms": invalid_symptoms
            }
        )

    # --------------------------------------
    # Create model input
    # --------------------------------------

    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=symptoms
    )

    # --------------------------------------
    # Activate selected symptoms
    # --------------------------------------

    for symptom in valid_symptoms:
        input_data.loc[0, symptom] = 1

    # --------------------------------------
    # Make prediction
    # --------------------------------------

    prediction = model.predict(input_data)[0]

    # --------------------------------------
    # Calculate model confidence
    # --------------------------------------

    confidence = None

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        confidence = round(
            float(max(probabilities)) * 100,
            2
        )

    # --------------------------------------
    # Return response
    # --------------------------------------

    return {
        "success": True,
        "predicted_disease": prediction,
        "confidence": confidence,
        "selected_symptoms": valid_symptoms,
        "invalid_symptoms": invalid_symptoms
    }