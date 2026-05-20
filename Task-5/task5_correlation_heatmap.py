"""
Growfinix Internship - Task 5
Visualize Correlations using Heatmap
Author: Nikhil
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATASET
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["species"] = iris.target

print("=" * 50)
print("   CORRELATION HEATMAP - Growfinix Task 5")
print("=" * 50)

print("\nFirst 5 rows of the dataset:")
print(df.head())

# ─────────────────────────────────────────────
# 2. CORRELATION MATRIX
# ─────────────────────────────────────────────
corr_matrix = df.corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(2))

# ─────────────────────────────────────────────
# 3. HEATMAP VISUALIZATION
# ─────────────────────────────────────────────
plt.figure(figsize=(8, 6))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    linecolor="white",
    square=True,
    vmin=-1,
    vmax=1,
)
plt.title("Feature Correlation Heatmap - Iris Dataset", fontsize=14, fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig("iris_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nCorrelation heatmap saved as iris_correlation_heatmap.png")

# ─────────────────────────────────────────────
# 4. INSIGHTS FROM CORRELATION
# ─────────────────────────────────────────────
print("\nCorrelation Insights:")
print("-" * 50)

# Find strong correlations (excluding self-correlation)
threshold = 0.7
for col in corr_matrix.columns:
    for row in corr_matrix.index:
        if col != row:
            val = corr_matrix.loc[row, col]
            if abs(val) >= threshold:
                relation = "strong positive" if val > 0 else "strong negative"
                print(f"  {row}  &  {col}")
                print(f"  --> Correlation: {val:.2f} ({relation})")
                print()

# ─────────────────────────────────────────────
# 5. PAIRWISE CORRELATION BAR CHART
# ─────────────────────────────────────────────
# Flatten upper triangle of correlation matrix for bar comparison
corr_pairs = (
    corr_matrix.where(
        pd.DataFrame(
            [[i < j for j in range(len(corr_matrix.columns))]
             for i in range(len(corr_matrix.columns))],
            index=corr_matrix.index,
            columns=corr_matrix.columns,
        )
    )
    .stack()
    .reset_index()
)
corr_pairs.columns = ["Feature 1", "Feature 2", "Correlation"]
corr_pairs["Pair"] = corr_pairs["Feature 1"].str[:10] + " &\n" + corr_pairs["Feature 2"].str[:10]
corr_pairs = corr_pairs.sort_values("Correlation", ascending=False)

colors = ["#E57373" if v < 0 else "#64B5F6" for v in corr_pairs["Correlation"]]

plt.figure(figsize=(10, 5))
bars = plt.bar(corr_pairs["Pair"], corr_pairs["Correlation"], color=colors, edgecolor="white", linewidth=0.8)
plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
plt.axhline(0.7, color="green", linewidth=0.8, linestyle=":", label="Strong positive threshold (0.7)")
plt.axhline(-0.7, color="red", linewidth=0.8, linestyle=":", label="Strong negative threshold (-0.7)")
plt.title("Pairwise Feature Correlations - Iris Dataset", fontsize=13, fontweight="bold")
plt.ylabel("Correlation Coefficient")
plt.ylim(-1.1, 1.1)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("iris_correlation_bar.png", dpi=150, bbox_inches="tight")
plt.close()

print("Pairwise correlation bar chart saved as iris_correlation_bar.png")
print("\nTask 5 complete! All outputs saved.")
