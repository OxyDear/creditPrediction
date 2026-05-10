"""
Скрипт обучения модели одобрения кредита.
Запустить один раз: python train_model.py
"""

import kagglehub
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import joblib
import json
import os

print("📥 Загрузка датасета...")
path = kagglehub.dataset_download("taweilo/loan-approval-classification-data")
print(f"Path to dataset files: {path}")

# Найти CSV файл
csv_file = None
for f in os.listdir(path):
    if f.endswith(".csv"):
        csv_file = os.path.join(path, f)
        break

if not csv_file:
    raise FileNotFoundError("CSV не найден в датасете")

print(f"📂 Читаем файл: {csv_file}")
df = pd.read_csv(csv_file)
print(f"Размер датасета: {df.shape}")
print(f"Колонки: {list(df.columns)}")
print(df.head(3))
print(df.dtypes)

# ──────────────────────────────────────────────
# Предобработка
# ──────────────────────────────────────────────

# Найти целевую колонку
target_col = None
for col in df.columns:
    if "loan_status" in col.lower() or "approval" in col.lower() or "approved" in col.lower():
        target_col = col
        break

if not target_col:
    # Последняя колонка как целевая
    target_col = df.columns[-1]

print(f"\n🎯 Целевая колонка: {target_col}")
print(df[target_col].value_counts())

# Кодирование целевой переменной
y = df[target_col].copy()
if y.dtype == object:
    y = (y.str.lower().isin(["approved", "yes", "1", "true", "y"])).astype(int)
else:
    y = (y == 1).astype(int)

X = df.drop(columns=[target_col])

# Список категориальных и числовых колонок
cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()

print(f"\nЧисловые признаки: {num_cols}")
print(f"Категориальные признаки: {cat_cols}")

# Сохранить информацию о признаках
encoders = {}
label_maps = {}

for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le
    label_maps[col] = {str(k): int(v) for k, v in zip(le.classes_, le.transform(le.classes_))}

# Заполнить пропуски
X[num_cols] = X[num_cols].fillna(X[num_cols].median())

# ──────────────────────────────────────────────
# Обучение
# ──────────────────────────────────────────────
print("\n🏋️ Обучение модели...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n📊 Метрики:")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")

# Важность признаков
feature_importance = dict(zip(X.columns, model.feature_importances_))
feature_importance_sorted = dict(sorted(feature_importance.items(), key=lambda x: x[1], reverse=True))
print(f"\n📈 Топ признаков: {list(feature_importance_sorted.items())[:10]}")

# ──────────────────────────────────────────────
# Сохранение
# ──────────────────────────────────────────────
os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/model.pkl")
joblib.dump(encoders, "model/encoders.pkl")

# Статистика по числовым колонкам (для подсказок и нормализации)
num_stats = {}
for col in num_cols:
    num_stats[col] = {
        "min": float(df[col].min()),
        "max": float(df[col].max()),
        "mean": float(df[col].mean()),
        "median": float(df[col].median()),
        "std": float(df[col].std()),
    }

meta = {
    "target_col": target_col,
    "feature_columns": list(X.columns),
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "label_maps": label_maps,
    "num_stats": num_stats,
    "feature_importance": feature_importance_sorted,
    "model_accuracy": float(roc_auc_score(y_test, y_prob)),
}

with open("model/meta.json", "w") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print("\n✅ Модель сохранена в папку model/")
print("   model/model.pkl")
print("   model/encoders.pkl")
print("   model/meta.json")
print("\n▶️  Теперь запустите: uvicorn app:app --reload")
