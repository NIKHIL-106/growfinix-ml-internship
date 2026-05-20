# 🧹 Data Cleaning using Python (Pandas)  
### Growfinix Internship – Task 3

---

## 📌 Overview
This project was developed as part of the Growfinix Internship (Task 3). It focuses on cleaning and preprocessing raw, messy data using Python and Pandas. Data cleaning is a crucial step in Machine Learning as it ensures data quality and improves model performance.

---

## 🎯 Objective
- Learn how to clean real-world messy datasets  
- Identify and handle missing values  
- Fix incorrect data types  
- Remove duplicate records  
- Prepare clean data for further analysis  

---

## 🛠️ Tech Stack
- Python  
- Pandas  
- Jupyter Notebook / Google Colab  

---

## 📂 Dataset
The dataset contains the following columns:
- Name  
- Age  
- Marks  

### Issues in Dataset:
- Missing values (Age, Marks)  
- Incorrect data types (e.g., "twenty")  
- Duplicate rows  

---

## ⚙️ Data Cleaning Steps
1. Load dataset using Pandas (`read_csv()`)  
2. Check missing values using `isnull().sum()`  
3. Convert incorrect data types using `to_numeric()`  
4. Handle missing values using `fillna()`  
5. Remove duplicate rows using `drop_duplicates()`  
6. Save cleaned dataset using `to_csv()`  

---

## 🔧 Techniques Used
- `isnull()` – Identify missing values  
- `fillna()` – Replace missing values  
- `dropna()` – Remove missing data (optional)  
- `to_numeric()` – Fix incorrect data types  
- `drop_duplicates()` – Remove duplicate rows  

---

## 📊 Results
- Missing values handled successfully  
- Incorrect data types converted  
- Duplicate rows removed  
- Clean dataset generated for further use  

---

## 📉 Output
- Cleaned dataset (`cleaned_data.csv`)  
- Improved data quality  
- Ready for Machine Learning models  

---

## 🧠 Learning Outcomes
- Understood importance of data cleaning in ML  
- Learned handling of missing and inconsistent data  
- Gained practical experience with Pandas  
- Improved data preprocessing and analytical skills  

---

## 🚀 Future Improvements
- Use larger and more complex datasets  
- Apply advanced data preprocessing techniques  
- Integrate with ML models for prediction  

---

## 📌 Conclusion
This project demonstrates the importance of data cleaning as a fundamental step in any data-driven application. Clean and well-structured data ensures better accuracy and reliability in Machine Learning models.

---

## 🏁 Internship Note
This project was completed as part of my Machine Learning Internship at **Growfinix**, under Task 3, focusing on data preprocessing and cleaning techniques.
