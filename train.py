import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


# =========================
# 1. Load datasets
# =========================

train_data = pd.read_csv("data/Training.csv")
test_data = pd.read_csv("data/Testing.csv")


# =========================
# 2. Clean column names
# =========================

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


# =========================
# 3. Remove unwanted column
# =========================

train_data = train_data.drop(
    columns=["Unnamed:_133"],
    errors="ignore"
)

test_data = test_data.drop(
    columns=["Unnamed:_133"],
    errors="ignore"
)


# =========================
# 4. Remove duplicate columns
# =========================

train_data = train_data.loc[
    :, ~train_data.columns.duplicated()
]

test_data = test_data.loc[
    :, ~test_data.columns.duplicated()
]


# =========================
# 5. Separate features/target
# =========================

X_train = train_data.drop(columns=["prognosis"])
y_train = train_data["prognosis"]

X_test = test_data.drop(columns=["prognosis"])
y_test = test_data["prognosis"]


# =========================
# 6. Match test columns
# =========================

X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)


# =========================
# 7. Train Decision Tree
# =========================

model = DecisionTreeClassifier(
    random_state=42
)

model.fit(X_train, y_train)

print("Training completed successfully! ✅")


# =========================
# 8. Evaluate model
# =========================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions
    )
)


# =========================
# 9. Save model
# =========================

os.makedirs("model", exist_ok=True)

model_path = "model/disease_model.pkl"

joblib.dump(
    model,
    model_path
)

print(f"\nModel saved successfully! ✅")
print(f"Location: {model_path}")