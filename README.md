# Task-1-Data-Preprocessing
1. task1_preprocessing.py

   
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Handle Missing Values
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

if 'Cabin' in df.columns:
    df.drop('Cabin', axis=1, inplace=True)

# Encode categorical columns
label_encoder = LabelEncoder()

for col in ['Sex', 'Embarked']:
    df[col] = label_encoder.fit_transform(df[col])

Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df['Age'] >= lower) & (df['Age'] <= upper)]

scaler = StandardScaler()

numeric_cols = ['Age', 'Fare']
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])


plt.figure(figsize=(8,5))
sns.boxplot(x=df['Age'])
plt.title("Age After Outlier Removal")
plt.savefig("boxplot.png")
plt.show()

# Save Cleaned Dataset
df.to_csv("cleaned_titanic.csv", index=False)

print("\nData Cleaning Completed Successfully!")


INTERVIEW QUESTIONS

1. Types of Missing Data
MCAR (Missing Completely At Random)
MAR (Missing At Random)
MNAR (Missing Not At Random)
2. Handling Categorical Variables

Using Label Encoding, One-Hot Encoding, Ordinal Encoding.

3. Normalization vs Standardization
Normalization scales data between 0 and 1.
Standardization converts data to mean = 0 and standard deviation = 1.
4. Detecting Outliers
Boxplots
IQR Method
Z-Score Method
5. Why Preprocessing is Important?

Improves data quality, model accuracy, and training efficiency.

6. One-Hot vs Label Encoding
One-Hot: Creates separate columns.
Label: Assigns numeric values.
7. Handling Data Imbalance
Oversampling
Undersampling
SMOTE
8. Can Preprocessing Affect Accuracy?

Yes, proper preprocessing significantly improves model performance.
