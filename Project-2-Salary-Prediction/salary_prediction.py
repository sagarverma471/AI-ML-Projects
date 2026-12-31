
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Create dataset
data = {
    "Experience": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Salary": [25000, 30000, 35000, 40000, 45000,
               50000, 55000, 60000, 65000, 70000]
}

df = pd.DataFrame(data)

# 2. Display dataset
print("Dataset:")
print(df)

# 3. Separate features and target
X = df[["Experience"]]
y = df["Salary"]

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

print("\nActual Salaries:")
print(y_test.values)

print("\nPredicted Salaries:")
print(y_pred)

# 7. Evaluate model
print("\nMean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 8. Display model parameters
print("\nSlope:", model.coef_)
print("Intercept:", model.intercept_)

# 9. Predict salary for new experience
new_data = pd.DataFrame({"Experience": [3, 6, 12, 15]})
predicted_salary = model.predict(new_data)

print("\nNew Salary Predictions:")
for exp, salary in zip(new_data["Experience"], predicted_salary):
    print(f"{exp} years experience: ₹{salary:.2f}")

# 10. Visualize results
plt.scatter(X, y, label="Actual Salary")
plt.plot(X, model.predict(X), color="red", label="Prediction Line")

plt.xlabel("Years of Experience")
plt.ylabel("Salary (₹)")
plt.title("Salary Prediction Using Linear Regression")
plt.legend()

plt.savefig("Project-2-Salary-Prediction/salary_prediction.png")
plt.show()
