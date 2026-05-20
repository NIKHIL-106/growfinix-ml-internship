# 🌸 Iris Flower Classifier using Machine Learning  
### Growfinix Internship – Task 4

---

## 📌 Overview
This project was developed as part of the Growfinix Internship (Task 4). It builds a Machine Learning classification model to identify Iris flower species — Setosa, Versicolor, and Virginica — based on their petal and sepal measurements. It uses the famous built-in Iris dataset from scikit-learn.

---

## 🎯 Objective
- Build a classifier to identify Iris flower species  
- Explore and visualize feature relationships using Seaborn  
- Train and compare KNN and Logistic Regression models  
- Predict species for new, unseen flower measurements  

---

## 🛠️ Tech Stack
- Python  
- Pandas  
- Scikit-learn  
- Seaborn  
- Matplotlib  

---

## 📂 Dataset
The built-in Iris dataset from `sklearn.datasets` contains 150 samples with 4 features:

| Feature | Description |
|---|---|
| Sepal Length (cm) | Length of the sepal |
| Sepal Width (cm) | Width of the sepal |
| Petal Length (cm) | Length of the petal |
| Petal Width (cm) | Width of the petal |

**Target Classes:** Setosa 🌸 | Versicolor 🌼 | Virginica 🌺  
Each class has 50 samples (perfectly balanced).

---

## ⚙️ How It Works
1. Load the Iris dataset using `sklearn.datasets.load_iris()`  
2. Explore data with `.info()`, `.describe()`, and value counts  
3. Visualize feature relationships using `seaborn.pairplot()`  
4. Split data using `train_test_split()` (80% train / 20% test)  
5. Train two models — KNN and Logistic Regression  
6. Evaluate using Accuracy Score and Classification Report  
7. Plot Confusion Matrices for both models  
8. Predict species for new flower measurements  

---

## 🤖 Models Used

### K-Nearest Neighbors (KNN)
- Classifies based on the k=5 nearest training points  
- Non-parametric, instance-based learner  

### Logistic Regression
- Probabilistic linear classifier  
- Trained with multi-class strategy  

---

## 📊 Results
- Both models achieved high accuracy on the Iris dataset  
- KNN and Logistic Regression both perform exceptionally well  
- Best model selected automatically and used for predictions  

---

## 📉 Outputs
- `iris_pairplot.png` — Seaborn pairplot of all features  
- `iris_confusion_matrix.png` — Confusion matrices for both models  
- Terminal classification reports with precision, recall, and F1-score  

---

## 🧠 Learning Outcomes
- Understood multi-class classification using ML  
- Learned to use `seaborn.pairplot()` for EDA  
- Practiced train-test splitting and model evaluation  
- Compared performance of KNN vs Logistic Regression  
- Gained hands-on experience with the classic Iris dataset  

---

## 🚀 Future Improvements
- Try advanced classifiers (SVM, Random Forest, Decision Tree)  
- Use cross-validation for more robust accuracy estimates  
- Build an interactive Streamlit web app for live predictions  
- Deploy the model as a REST API  

---

## 📌 Conclusion
This project demonstrates how Machine Learning classification models can accurately identify flower species based on physical measurements. The Iris dataset is an ideal starting point for understanding multi-class classification, model evaluation, and data visualization in a real-world context.

---

## 🏁 Internship Note
This project was completed as part of my Machine Learning Internship at **Growfinix**, under Task 4, focusing on classification models, exploratory data analysis, and model comparison using scikit-learn.
