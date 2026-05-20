# TASK 2: Predict Student Marks using Linear Regression

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Step 2: Create Dataset (or load from CSV if already created)
data = pd.read_csv("student_data.csv")

# Step 3: Display Data
print("Dataset:\n", data)

# Step 4: Visualize Data
plt.scatter(data["Hours"], data["Marks"])
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Hours vs Marks")
plt.show()

# Step 5: Prepare Data
X = data[["Hours"]]   # Independent variable
y = data["Marks"]     # Dependent variable

# Step 6: Train Model
model = LinearRegression()
model.fit(X, y)

# Step 7: Make Prediction
hours = float(input("Enter hours studied: "))
predicted_marks = model.predict([[hours]])

print(f"Predicted Marks for {hours} hours: {predicted_marks[0]:.2f}")

# Step 8: Evaluate Model
y_pred = model.predict(X)

print("\nModel Evaluation:")
print("R2 Score:", r2_score(y, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y, y_pred))

# Step 9: Plot Regression Line
plt.scatter(X, y)
plt.plot(X, y_pred)
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.title("Regression Line")
plt.show()