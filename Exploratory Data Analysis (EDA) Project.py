# ==========================================
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# ==========================================

# Import Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------
# Load Dataset
# ------------------------------------------

df = pd.read_csv("dataset.csv")

# Display First 5 Rows
print("First 5 Rows of Dataset:")
print(df.head())

# ------------------------------------------
# Basic Information
# ------------------------------------------

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------
# Check Missing Values
# ------------------------------------------

print("\nMissing Values:")
print(df.isnull().sum())

# ------------------------------------------
# Handle Missing Values
# ------------------------------------------

# Fill Numerical Missing Values with Mean
numerical_columns = df.select_dtypes(include=np.number).columns

for col in numerical_columns:
    df[col].fillna(df[col].mean(), inplace=True)

# Fill Categorical Missing Values with Mode
categorical_columns = df.select_dtypes(include='object').columns

for col in categorical_columns:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ------------------------------------------
# Remove Duplicate Records
# ------------------------------------------

print("\nDuplicate Records Before Removal:")
print(df.duplicated().sum())

df.drop_duplicates(inplace=True)

print("Duplicate Records After Removal:")
print(df.duplicated().sum())

# ------------------------------------------
# Correlation Heatmap
# ------------------------------------------

plt.figure(figsize=(10,6))

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm'
)

plt.title("Correlation Heatmap")

plt.savefig("images/correlation_heatmap.png")

plt.show()

# ------------------------------------------
# Distribution Plot
# ------------------------------------------

# Replace 'Sales' with your numerical column
plt.figure(figsize=(8,5))

sns.histplot(
    df['Sales'],
    kde=True
)

plt.title("Distribution Plot")
plt.xlabel("Sales")
plt.ylabel("Frequency")

plt.savefig("images/distribution_plot.png")

plt.show()

# ------------------------------------------
# Boxplot for Outlier Detection
# ------------------------------------------

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df['Sales']
)

plt.title("Outlier Detection")

plt.savefig("images/outlier_detection.png")

plt.show()

# ------------------------------------------
# Count Plot
# ------------------------------------------

# Replace 'Category' with your categorical column
plt.figure(figsize=(8,5))

sns.countplot(
    x='Category',
    data=df
)

plt.title("Category Distribution")
plt.xticks(rotation=45)

plt.savefig("images/category_distribution.png")

plt.show()

# ------------------------------------------
# Pairplot
# ------------------------------------------

sns.pairplot(df.select_dtypes(include=np.number))

plt.savefig("images/pairplot.png")

plt.show()

# ------------------------------------------
# Trend Analysis
# ------------------------------------------

# Convert Date Column
df['Date'] = pd.to_datetime(df['Date'])

# Extract Month
df['Month'] = df['Date'].dt.month

monthly_sales = df.groupby('Month')['Sales'].sum()

plt.figure(figsize=(10,6))

monthly_sales.plot(
    kind='line',
    marker='o'
)

plt.title("Monthly Trend Analysis")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)

plt.savefig("images/trend_analysis.png")

plt.show()

# ------------------------------------------
# Save Cleaned Dataset
# ------------------------------------------

df.to_csv("cleaned_dataset.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

# ------------------------------------------
# Final Conclusion
# ------------------------------------------

print("\nExploratory Data Analysis Completed Successfully!")