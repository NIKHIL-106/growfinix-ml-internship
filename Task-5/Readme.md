# 🔥 Visualize Correlations using Heatmap  
### Growfinix Internship – Task 5

---

## 📌 Overview
This project was developed as part of the Growfinix Internship (Task 5). It focuses on understanding relationships between numerical features using a correlation matrix and heatmap visualization. Feature correlation analysis is a critical step in Exploratory Data Analysis (EDA) that helps identify which features are related and guides feature selection for Machine Learning models.

---

## 🎯 Objective
- Compute the correlation matrix using `df.corr()`  
- Visualize feature correlations using `seaborn.heatmap()`  
- Annotate the heatmap with actual correlation values (`annot=True`)  
- Identify strong positive and negative relationships between features  
- Use color coding to distinguish correlation strength and direction  

---

## 🛠️ Tech Stack
- Python  
- Pandas  
- Seaborn  
- Matplotlib  
- Scikit-learn (for Iris dataset)  

---

## 📂 Dataset
The built-in **Iris dataset** from `sklearn.datasets` is used, containing 150 samples with 4 numerical features:

| Feature | Description |
|---|---|
| Sepal Length (cm) | Length of the sepal |
| Sepal Width (cm) | Width of the sepal |
| Petal Length (cm) | Length of the petal |
| Petal Width (cm) | Width of the petal |

---

## ⚙️ How It Works
1. Load the Iris dataset and create a Pandas DataFrame  
2. Compute the correlation matrix using `df.corr()`  
3. Plot a heatmap using `seaborn.heatmap()` with `annot=True`  
4. Apply `coolwarm` colormap: red = positive, blue = negative  
5. Extract and print all strongly correlated pairs (threshold ≥ 0.7)  
6. Plot a bar chart of all pairwise correlations for comparison  

---

## 🎨 Visualization Outputs

### Heatmap (`iris_correlation_heatmap.png`)
- Color-coded grid where each cell shows the correlation coefficient  
- `annot=True` displays exact values on each cell  
- `vmin=-1, vmax=1` ensures the full correlation range is shown  

### Bar Chart (`iris_correlation_bar.png`)
- Ranks all feature pairs by correlation strength  
- Blue bars = positive correlation, Red bars = negative correlation  
- Threshold lines mark the strong relationship boundaries  

---

## 📊 Correlation Interpretation

| Correlation Value | Meaning |
|---|---|
| +1.0 | Perfect positive relationship |
| +0.7 to +0.9 | Strong positive relationship |
| 0.0 | No relationship |
| -0.7 to -0.9 | Strong negative relationship |
| -1.0 | Perfect negative relationship |

---

## 🔍 Key Insights (Iris Dataset)
- **Petal Length & Petal Width** — Strong positive correlation (~0.96)  
- **Petal Length & Sepal Length** — Strong positive correlation (~0.87)  
- **Petal Width & Sepal Length** — Strong positive correlation (~0.82)  
- **Sepal Width & Petal Length** — Negative correlation (~-0.43)  

---

## 🧠 Learning Outcomes
- Understood how to compute and interpret a correlation matrix  
- Learned to use `seaborn.heatmap()` for feature relationship visualization  
- Identified which features are most correlated for model improvement  
- Gained insight into positive and negative feature dependencies  

---

## 🚀 Future Improvements
- Apply to larger datasets like Titanic or House Prices  
- Use correlation analysis for feature selection before model training  
- Explore partial correlations and multicollinearity detection  

---

## 📌 Conclusion
This project demonstrates how correlation heatmaps are a powerful tool in EDA. By visualizing feature relationships, we can identify redundant features, understand data structure, and make informed decisions for building better Machine Learning models.

---

## 🏁 Internship Note
This project was completed as part of my Machine Learning Internship at **Growfinix**, under Task 5, focusing on feature correlation analysis and data visualization using Seaborn.
