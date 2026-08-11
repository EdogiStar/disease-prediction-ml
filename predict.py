import pandas as pd
import joblib


# =========================
# 1. Load trained model
# =========================

MODEL_PATH = "model/disease_model.pkl"

model = joblib.load(MODEL_PATH)

print("Model loaded successfully! ✅")


# =========================
# 2. Get model symptoms
# =========================

symptoms = list(model.feature_names_in_)


# =========================
# 3. Display symptoms
# =========================

print("\n==============================")
print("   DISEASE PREDICTION SYSTEM")
print("==============================")

print("\nAvailable symptoms:")

for i, symptom in enumerate(symptoms, start=1):
    print(f"{i}. {symptom}")


# =========================
# 4. Get user input
# =========================

while True:

    user_input = input(
        "\nEnter symptom numbers separated by commas: "
    ).strip()

    try:

        selected_numbers = [
            int(number.strip())
            for number in user_input.split(",")
            if number.strip()
        ]

        if not selected_numbers:
            print("Please enter at least one symptom.")
            continue

        invalid_numbers = [
            number
            for number in selected_numbers
            if number < 1 or number > len(symptoms)
        ]

        if invalid_numbers:

            print(
                f"Invalid symptom number(s): "
                f"{invalid_numbers}"
            )

            print(
                f"Please choose numbers between "
                f"1 and {len(symptoms)}."
            )

            continue

        break

    except ValueError:

        print(
            "Invalid input. Example: 3,6,15"
        )


# =========================
# 5. Remove duplicates
# =========================

selected_numbers = list(
    dict.fromkeys(selected_numbers)
)


# =========================
# 6. Convert numbers
#    to symptoms
# =========================

selected_symptoms = [
    symptoms[number - 1]
    for number in selected_numbers
]


print("\nSelected symptoms:")

for symptom in selected_symptoms:
    print(f"- {symptom}")


# =========================
# 7. Create model input
# =========================

input_data = pd.DataFrame(
    0,
    index=[0],
    columns=symptoms
)


# =========================
# 8. Activate symptoms
# =========================

for symptom in selected_symptoms:
    input_data.loc[0, symptom] = 1


# =========================
# 9. Make prediction
# =========================

prediction = model.predict(input_data)[0]


# =========================
# 10. Display result
# =========================

print("\n==============================")
print(f"Predicted Disease: {prediction}")
print("==============================")