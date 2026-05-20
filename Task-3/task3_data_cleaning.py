# TASK 3: Data Cleaning Practice

import pandas as pd

# Step 1: Load Dataset
data = pd.read_csv("dirty_data.csv")

print("Original Data:\n")
print(data)

# Step 2: Check Missing Values
print("\n Missing Values in Each Column:\n")
print(data.isnull().sum())

# Step 3: Convert Data Types (Age column)
# Convert non-numeric values (like "twenty") to NaN
data["Age"] = pd.to_numeric(data["Age"], errors="coerce")

# Step 4: Handle Missing Values
# Fill missing Age and Marks with mean
data["Age"].fillna(data["Age"].mean(), inplace=True)
data["Marks"].fillna(data["Marks"].mean(), inplace=True)

# Step 5: Remove Duplicate Rows
data = data.drop_duplicates()

# Step 6: Final Check
print("\n Cleaned Data:\n")
print(data)

print("\n Missing Values After Cleaning:\n")
print(data.isnull().sum())

# Step 7: Save Cleaned Dataset
data.to_csv("cleaned_data.csv", index=False)

print("\n✅ Cleaned dataset saved as 'cleaned_data.csv'")