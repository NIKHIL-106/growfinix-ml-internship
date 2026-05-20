"""
Growfinix Internship - Task 4
Iris Flower Classifier using Machine Learning
Author: Nikhil
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = iris.target
df["species_name"] = df["species"].map(
    {0: "Setosa", 1: "Versicolor", 2: "Virginica"}
)

print("=" * 50)
print("   IRIS FLOWER CLASSIFIER - Growfinix Task 4")
print("=" * 50)

# ─────────────────────────────────────────────
# 2. DATA EXPLORATION
# ─────────────────────────────────────────────
print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nSpecies Distribution:")
print(df["species_name"].value_counts())

# ─────────────────────────────────────────────
# 3. VISUALIZATION - Seaborn Pairplot
# ─────────────────────────────────────────────
print("\nGenerating pairplot...")
pair_grid = sns.pairplot(
    df.drop(columns=["species"]),
    hue="species_name",
    palette={"Setosa": "#4FC3F7", "Versicolor": "#81C784", "Virginica": "#BA68C8"},
    plot_kws={"alpha": 0.75, "edgecolor": "white", "s": 60},
    diag_kind="kde",
)
pair_grid.fig.suptitle(
    "Iris Dataset - Feature Relationships", y=1.02, fontsize=14, fontweight="bold"
)
pair_grid.fig.savefig("iris_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────
# 4. TRAIN-TEST SPLIT
# ─────────────────────────────────────────────
X = df[iris.feature_names]
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain samples : {len(X_train)}")
print(f"Test  samples : {len(X_test)}")

# ─────────────────────────────────────────────
# 5. MODEL TRAINING
# ─────────────────────────────────────────────
models = {
    "K-Nearest Neighbors (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = {"model": model, "y_pred": y_pred, "accuracy": acc}
    print(f"\n{name}")
    print(f"Accuracy : {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Best model
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_model = results[best_name]["model"]
print(f"\nBest Model: {best_name} ({results[best_name]['accuracy'] * 100:.2f}%)")

# ─────────────────────────────────────────────
# 6. CONFUSION MATRIX
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Confusion Matrices - Iris Classifier", fontsize=15, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=iris.target_names,
        yticklabels=iris.target_names,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(f"{name}\nAccuracy: {res['accuracy'] * 100:.2f}%", fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("iris_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# ─────────────────────────────────────────────
# 7. PREDICT FOR NEW FLOWER MEASUREMENTS
# ─────────────────────────────────────────────
species_map = {0: "Setosa", 1: "Versicolor", 2: "Virginica"}

new_flowers = pd.DataFrame(
    {
        "sepal length (cm)": [5.1, 6.5, 7.2],
        "sepal width (cm)": [3.5, 2.8, 3.0],
        "petal length (cm)": [1.4, 4.6, 5.8],
        "petal width (cm)": [0.2, 1.5, 2.2],
    }
)

print("\nPredicting species for new flower measurements:")
print(new_flowers.to_string(index=False))

predictions = best_model.predict(new_flowers)
print("\nPredicted Species:")
for i, pred in enumerate(predictions):
    print(f"  Flower {i + 1} -> {species_map[pred]}")
