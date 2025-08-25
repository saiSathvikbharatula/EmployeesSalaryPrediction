import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

# 1. Load dataset
df = pd.read_csv("adult 3.csv")

#  Ensure target column exists
target = "income"

#  Add experience column if missing
if "experience" not in df.columns:
    df["experience"] = df["age"] // 4   # heuristic: quarter of age

#  Features (must match app.py)
features = ["age", "education", "occupation", "hours-per-week", "experience"]

# Drop rows with missing values
df = df.dropna(subset=features + [target])

X = df[features]
y = df[target]

# 2. Preprocessing
categorical = ["education", "occupation"]
numerical = ["age", "hours-per-week", "experience"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical)
    ]
)

# 3. Pipeline with model
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", GradientBoostingClassifier(random_state=42)) 
])

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# 5. Evaluate
print(" Model test accuracy:", pipeline.score(X_test, y_test))

# Predictions
y_pred = pipeline.predict(X_test)

# Classification report
print("\n Classification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=pipeline.classes_, yticklabels=pipeline.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

# Save confusion matrix
plt.savefig("confusion_matrix.png")
print("Confusion matrix saved as confusion_matrix.png")
plt.show()

joblib.dump(pipeline, "best_model.pkl")
print(" Pipeline saved as best_model.pkl")
