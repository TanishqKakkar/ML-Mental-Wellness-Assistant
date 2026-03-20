# =========================================================
# FULL CORRELATION MATRIX (ALL COLUMNS)
# =========================================================

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

print("📊 FULL CORRELATION ANALYSIS STARTED")

# -----------------------------
# LOAD DATA
# -----------------------------
df = pd.read_csv("data/Sample_arvyax_reflective_processed_dataset.xlsx - Dataset_120.csv")

print("✅ Data Loaded")
print("Shape:", df.shape)


# -----------------------------
# DROP ID (useless)
# -----------------------------
if 'id' in df.columns:
    df = df.drop(columns=['id'])


# -----------------------------
# HANDLE TEXT COLUMN
# -----------------------------
# Convert text → simple numeric feature (length)
if 'journal_text' in df.columns:
    df['text_length'] = df['journal_text'].apply(lambda x: len(str(x)))
    df = df.drop(columns=['journal_text'])


# -----------------------------
# ENCODE REMAINING CATEGORICALS
# -----------------------------
from sklearn.preprocessing import LabelEncoder

for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))


# -----------------------------
# COMPUTE CORRELATION MATRIX
# -----------------------------
corr_matrix = df.corr()

print("\n📊 Correlation Matrix:\n")
print(corr_matrix)


# -----------------------------
# SORT BY INTENSITY
# -----------------------------
if 'intensity' in corr_matrix.columns:
    print("\n🔥 Correlation with INTENSITY:\n")
    print(corr_matrix['intensity'].sort_values(ascending=False))


# -----------------------------
# SORT BY EMOTIONAL (encoded)
# -----------------------------
if 'emotional' in corr_matrix.columns:
    print("\n🔥 Correlation with EMOTIONAL:\n")
    print(corr_matrix['emotional'].sort_values(ascending=False))


# -----------------------------
# HEATMAP
# -----------------------------
plt.figure(figsize=(12,8))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Full Feature Correlation Matrix")
plt.show()


print("\n✅ FULL CORRELATION ANALYSIS COMPLETED")