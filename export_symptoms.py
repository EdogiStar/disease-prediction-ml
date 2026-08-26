import joblib
import json

MODEL_PATH = "model/disease_model.pkl"
OUTPUT_PATH = "model_symptoms.json"

model = joblib.load(MODEL_PATH)

symptoms = list(model.feature_names_in_)

with open(OUTPUT_PATH, "w") as file:
    json.dump(
        {
            "success": True,
            "count": len(symptoms),
            "symptoms": symptoms
        },
        file,
        indent=2
    )

print(f"Exported {len(symptoms)} symptoms successfully!")
print(f"Saved to: {OUTPUT_PATH}")