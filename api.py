from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib


# ==========================================
# 1. Configuration
# ==========================================

MODEL_PATH = "model/disease_model.pkl"

# Minimum number of symptoms required
MIN_SYMPTOMS = 3

# Minimum model confidence for a strong prediction
CONFIDENCE_THRESHOLD = 40.0


# ==========================================
# 2. Load trained model
# ==========================================

try:

    model = joblib.load(MODEL_PATH)

    print(
        "Random Forest model loaded successfully! ✅"
    )

except Exception as error:

    print(
        f"Failed to load model: {error}"
    )

    model = None


# ==========================================
# 3. Create FastAPI application
# ==========================================

app = FastAPI(
    title="MediPredict Disease Prediction API",
    description=(
        "Machine Learning API for predicting "
        "possible diseases based on symptoms."
    ),
    version="2.0.0"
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
    Return the symptoms/features expected
    by the trained model.
    """

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )

    return list(
        model.feature_names_in_
    )


# ==========================================
# 6. Root endpoint
# ==========================================

@app.get("/")
def root():

    return {
        "success": True,
        "message": "MediPredict Disease Prediction API is running! 🚀",
        "status": "online",
        "model": "Random Forest"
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
        "model": "Random Forest",
        "model_loaded": True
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
def predict_disease(
    request: PredictionRequest
):

    # --------------------------------------
    # Check model
    # --------------------------------------

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available."
        )


    # --------------------------------------
    # Get model symptoms
    # --------------------------------------

    model_symptoms = get_model_symptoms()


    # --------------------------------------
    # Clean submitted symptoms
    # --------------------------------------

    cleaned_symptoms = [
        clean_column_name(symptom)
        for symptom in request.symptoms
    ]


    # --------------------------------------
    # Remove duplicates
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
        if symptom in model_symptoms
    ]

    invalid_symptoms = [
        symptom
        for symptom in cleaned_symptoms
        if symptom not in model_symptoms
    ]


    # --------------------------------------
    # Make sure valid symptoms exist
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
    # Minimum symptom requirement
    # --------------------------------------

    if len(valid_symptoms) < MIN_SYMPTOMS:

        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    f"Please provide at least "
                    f"{MIN_SYMPTOMS} symptoms "
                    "for a more meaningful prediction."
                ),
                "minimum_symptoms": MIN_SYMPTOMS,
                "provided_symptoms": len(valid_symptoms),
                "selected_symptoms": valid_symptoms,
                "invalid_symptoms": invalid_symptoms
            }
        )


    # --------------------------------------
    # Create model input
    # --------------------------------------

    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model_symptoms
    )


    # --------------------------------------
    # Activate selected symptoms
    # --------------------------------------

    for symptom in valid_symptoms:

        input_data.loc[
            0,
            symptom
        ] = 1


    # --------------------------------------
    # Make prediction
    # --------------------------------------

    prediction = model.predict(
        input_data
    )[0]


    # --------------------------------------
    # Get prediction probabilities
    # --------------------------------------

    probabilities = model.predict_proba(
        input_data
    )[0]


    # --------------------------------------
    # Sort predictions by probability
    # --------------------------------------

    ranked_indices = probabilities.argsort()[::-1]


    # --------------------------------------
    # Get top 3 predictions
    # --------------------------------------

    top_predictions = []

    for index in ranked_indices[:3]:

        disease = model.classes_[index]

        probability = float(
            probabilities[index] * 100
        )

        top_predictions.append(
            {
                "disease": disease,
                "confidence": round(
                    probability,
                    2
                )
            }
        )


    # --------------------------------------
    # Primary prediction confidence
    # --------------------------------------

    confidence = top_predictions[0][
        "confidence"
    ]


    # --------------------------------------
    # Determine confidence status
    # --------------------------------------

    is_confident = (
        confidence >= CONFIDENCE_THRESHOLD
    )


    if is_confident:

        prediction_status = "strong"

        message = (
            "The model identified a likely "
            "condition based on the symptoms "
            "provided."
        )

    else:

        prediction_status = "uncertain"

        message = (
            "The model is uncertain based on "
            "the symptoms provided. Additional "
            "symptoms or professional medical "
            "evaluation may be needed."
        )


    # --------------------------------------
    # Return response
    # --------------------------------------

    return {

        "success": True,

        "predicted_disease": prediction,

        "confidence": confidence,

        "prediction_status": prediction_status,

        "message": message,

        "top_predictions": top_predictions,

        "selected_symptoms": valid_symptoms,

        "invalid_symptoms": invalid_symptoms,

        "minimum_symptoms": MIN_SYMPTOMS,

        "confidence_threshold": CONFIDENCE_THRESHOLD,

        "disclaimer": (
            "This prediction is for informational "
            "purposes only and is not a medical "
            "diagnosis. Please consult a qualified "
            "healthcare professional for proper "
            "evaluation."
        )
    }