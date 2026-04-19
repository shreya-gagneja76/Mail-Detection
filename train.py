import os
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1 — Load dataset (handles both spam.csv and spam_dataset.csv)
# ─────────────────────────────────────────────────────────────────────────────

# Auto-detect whichever CSV is present in the current folder
if os.path.exists("spam.csv"):
    csv_file = "spam.csv"
elif os.path.exists("spam_dataset.csv"):
    csv_file = "spam_dataset.csv"
else:
    raise FileNotFoundError(
        "\n\n❌  No dataset found!\n"
        "    Place spam.csv (Kaggle UCI dataset) in the same folder as train.py\n"
        "    Download from: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset\n"
    )

print(f"📂  Loading: {csv_file}")

# latin-1 encoding handles special characters in the Kaggle SMS dataset
df = pd.read_csv(csv_file, encoding="latin-1")

print(f"✅  Loaded {len(df)} rows | Columns: {df.columns.tolist()}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2 — Normalize columns
#  Kaggle SMS dataset uses: v1 (ham/spam), v2 (message text), + 3 junk columns
#  Your custom dataset uses: message_content, is_spam
# ─────────────────────────────────────────────────────────────────────────────

if "v1" in df.columns and "v2" in df.columns:
    # Kaggle UCI SMS format
    df = df[["v1", "v2"]].copy()
    df.columns = ["label", "message_content"]
    df["is_spam"] = (df["label"] == "spam").astype(int)
    df = df[["message_content", "is_spam"]]
    print("📋  Detected Kaggle UCI format (v1/v2 columns) — converted automatically")

elif "message_content" in df.columns and "is_spam" in df.columns:
    # Your custom format — already correct
    df = df[["message_content", "is_spam"]]
    print("📋  Detected custom format (message_content/is_spam) — no conversion needed")

else:
    raise ValueError(
        f"\n\n❌  Unexpected columns: {df.columns.tolist()}\n"
        f"    Expected either:\n"
        f"      • Kaggle format:  v1, v2\n"
        f"      • Custom format:  message_content, is_spam\n"
    )

# Drop any nulls
df = df.dropna(subset=["message_content", "is_spam"])
print(f"📊  Dataset: {len(df)} rows | Spam: {df['is_spam'].sum()} ({df['is_spam'].mean():.1%}) | Ham: {(df['is_spam']==0).sum()}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3 — Vectorise with TF-IDF
# ─────────────────────────────────────────────────────────────────────────────
vectorizer = TfidfVectorizer(stop_words="english", min_df=2, max_features=10_000)
X = vectorizer.fit_transform(df["message_content"])
y = df["is_spam"]

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4 — Train / test split
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"🔀  Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5 — Train
# ─────────────────────────────────────────────────────────────────────────────
model = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0)
model.fit(X_train, y_train)
print("🧠  Model trained!")

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6 — Evaluate
# ─────────────────────────────────────────────────────────────────────────────
predictions = model.predict(X_test)
print("\n── Classification Report ──────────────────────────────")
print(classification_report(y_test, predictions, target_names=["Not Spam", "Spam"]))

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7 — Save (app.py loads these two files)
# ─────────────────────────────────────────────────────────────────────────────
pickle.dump(model,      open("spam_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("✅  Saved: spam_model.pkl & vectorizer.pkl")
print("🚀  Now run: streamlit run app.py")