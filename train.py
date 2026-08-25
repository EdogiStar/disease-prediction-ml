import os
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# ==========================================
# 1. Configuration
# ==========================================

TRAIN_PATH = "data/Training.csv"
TEST_PATH = "data/Testing.csv"
MODEL_PATH = "model/disease_model.pkl"


# ==========================================
# 2. Load datasets
# ==========================================

print("==============================")
print("DISEASE PREDICTION MODEL")
print("==============================")

print("\nLoading datasets...")

train_data = pd.read_csv(TRAIN_PATH)
test_data = pd.read_csv(TEST_PATH)

print(f"Training records: {len(train_data)}")
print(f"Testing records:  {len(test_data)}")


# ==========================================
# 3. Clean column names
# ==========================================

def clean_column_name(column):
    return (
        column
        .strip()
        .replace(" ", "_")
        .replace(".", "")
    )


train_data.columns = [
    clean_column_name(column)
    for column in train_data.columns
]

test_data.columns = [
    clean_column_name(column)
    for column in test_data.columns
]


# ==========================================
# 4. Remove unwanted columns
# ==========================================

train_data = train_data.drop(
    columns=["Unnamed:_133"],
    errors="ignore"
)

test_data = test_data.drop(
    columns=["Unnamed:_133"],
    errors="ignore"
)


# ==========================================
# 5. Remove duplicate columns
# ==========================================

train_data = train_data.loc[
    :, ~train_data.columns.duplicated()
]

test_data = test_data.loc[
    :, ~test_data.columns.duplicated()
]


# ==========================================
# 6. Separate features and target
# ==========================================

X_train = train_data.drop(
    columns=["prognosis"]
)

y_train = train_data["prognosis"]

X_test = test_data.drop(
    columns=["prognosis"]
)

y_test = test_data["prognosis"]


# ==========================================
# 7. Match test features to training features
# ==========================================

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)


# ==========================================
# 8. Remove duplicate training patterns
# ==========================================

print("\nRemoving duplicate symptom patterns...")

training_combined = X_train.copy()

training_combined["prognosis"] = y_train.values

original_training_records = len(
    training_combined
)

training_combined = training_combined.drop_duplicates()

X_train = training_combined.drop(
    columns=["prognosis"]
)

y_train = training_combined["prognosis"]


removed_records = (
    original_training_records
    - len(training_combined)
)

print(
    f"Original training records: "
    f"{original_training_records}"
)

print(
    f"Unique training records:   "
    f"{len(training_combined)}"
)

print(
    f"Removed duplicates:        "
    f"{removed_records}"
)


# ==========================================
# 9. Train Random Forest
# ==========================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)

print(
    "Random Forest trained successfully! ✅"
)


# ==========================================
# 10. Evaluate model
# ==========================================

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")


predictions = model.predict(X_test)


accuracy = accuracy_score(
    y_test,
    predictions
)


print(
    f"\nModel Accuracy: "
    f"{accuracy * 100:.2f}%"
)


print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ==========================================
# 11. Display model information
# ==========================================

print("\n==============================")
print("MODEL INFORMATION")
print("==============================")


print(
    f"Number of features: "
    f"{len(model.feature_names_in_)}"
)

print(
    f"Number of diseases: "
    f"{len(model.classes_)}"
)

print(
    f"Number of trees: "
    f"{model.n_estimators}"
)


# ==========================================
# 12. Save model
# ==========================================

os.makedirs(
    "model",
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_PATH
)


# ==========================================
# 13. Confirm save
# ==========================================

print("\n==============================")
print("MODEL SAVED")
print("==============================")

print(
    "Model saved successfully! ✅"
)

print(
    f"Location: {MODEL_PATH}"
)

print("\nTraining completed! 🚀")