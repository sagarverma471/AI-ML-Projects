import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create dataset
data = {
    "Name": ["Aman", "Riya", "Rahul", "Priya", "Karan"],
    "Age": [19, 20, 20, 21, 20],
    "Study_Hours": [5, 6, 3, 4, 2],
    "Marks": [85, 90, 65, 95, 83.75]
}

df = pd.DataFrame(data)

# Explore data
print("First Five Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

# Correlation
print("\nCorrelation:")
print(df[["Age", "Study_Hours", "Marks"]].corr())

# Scatter plot
sns.scatterplot(data=df, x="Study_Hours", y="Marks")
plt.title("Study Hours vs Marks")
plt.savefig("study_hours_vs_marks.png")
plt.show()