
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Create dataset
data = {
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Attendance": [40, 45, 50, 55, 60, 70, 75, 80, 90, 95],
    "Result": ["Fail", "Fail", "Fail", "Fail", "Pass",
               "Pass", "Pass", "Pass", "Pass", "Pass"]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)

# 2. Separate features and target
X = df[["Study_Hours", "Attendance"]]
y = df["Result"]

# 3. Encode target labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nEncoded Classes:")
print(encoder.classes_)

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# 5. Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

print("\nActual Results:")
print(y_test)

print("\nPredicted Results:")
print(y_pred)

# 7. Evaluate model
print("\nAccuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=encoder.classes_,
    zero_division=0
))

# 8. Predict new students
new_students = pd.DataFrame({
    "Study_Hours": [2, 5, 8, 10],
    "Attendance": [45, 60, 85, 95]
})

new_predictions = model.predict(new_students)
results = encoder.inverse_transform(new_predictions)

print("\nNew Student Predictions:")
for i in range(len(new_students)):
    print(
        f"Study Hours: {new_students.iloc[i]['Study_Hours']}, "
        f"Attendance: {new_students.iloc[i]['Attendance']}%, "
        f"Predicted Result: {results[i]}"
    )

# 9. Visualize dataset
plt.scatter(
    df["Study_Hours"],
    df["Attendance"],
    c=y_encoded
)

plt.xlabel("Study Hours")
plt.ylabel("Attendance (%)")
plt.title("Student Result Classification Dataset")
plt.colorbar(label="Encoded Result")
plt.savefig("Project-3-Classification/classification.png")
plt.show()
