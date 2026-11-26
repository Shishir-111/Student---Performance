import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
DATA_PATH = "dataset/student_data.csv"
REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)
df = pd.read_csv(DATA_PATH)
print("\\n--- First five rows ---")
print(df.head())
print("\\n--- Dataset shape ---")
print(df.shape)
print("\\n--- Data types and non-null counts ---")
df.info()
print("\\n--- Statistical summary ---")
print(df.describe())
print("\\n--- Missing values ---")
print(df.isnull().sum())
print("\\n--- Duplicate rows ---")
print(df.duplicated().sum())
# Remove exact duplicate rows for this analysis.
df = df.drop_duplicates()
# Calculate correlations between numeric columns.
correlation = df.corr(numeric_only=True)
plt.figure(figsize=(9, 6))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Student Feature Correlation")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/correlation_heatmap.png", dpi=150)
plt.show()
# Study hours compared with final marks.
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="study_hours", y="final_marks")
plt.title("Study Hours vs Final Marks")
plt.xlabel("Daily Study Hours")
plt.ylabel("Final Marks")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/study_hours_vs_marks.png", dpi=150)
plt.show()
# Distribution of final marks.
plt.figure(figsize=(8, 5))
sns.histplot(df["final_marks"], bins=20, kde=True)
plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.tight_layout()
plt.savefig(f"{REPORT_DIR}/final_marks_distribution.png", dpi=150)
plt.show()
print("\\nEDA completed. Charts saved in reports/.")