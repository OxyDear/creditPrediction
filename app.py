"""
FastAPI бэкенд для предсказания одобрения кредита.
Запуск: uvicorn app:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, Cookie
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import joblib
import json
import sqlite3
import hashlib
import secrets
import pandas as pd
from pathlib import Path
from typing import Any
import os

# ──────────────────────────────────────────────
# Загрузка модели
# ──────────────────────────────────────────────
MODEL_DIR = Path("model")

if not (MODEL_DIR / "model.pkl").exists():
    raise RuntimeError("Модель не найдена. Запустите: python train_model.py")

model     = joblib.load(MODEL_DIR / "model.pkl")
encoders  = joblib.load(MODEL_DIR / "encoders.pkl")

with open(MODEL_DIR / "meta.json") as f:
    meta = json.load(f)

FEATURE_COLUMNS    = meta["feature_columns"]
CAT_COLS           = meta["cat_cols"]
NUM_COLS           = meta["num_cols"]
LABEL_MAPS         = meta["label_maps"]
NUM_STATS          = meta["num_stats"]
FEATURE_IMPORTANCE = meta["feature_importance"]

# Поля, скрытые от формы (вычисляются автоматически)
HIDDEN_FIELDS = {"loan_percent_income"}

# Только эти поля попадают в рекомендации (реально изменяемые пользователем)
# Числовые: можно улучшить со временем
# Категориальные: можно выбрать другой вариант при подаче заявки
ACTIONABLE_FIELDS = {
    "loan_amnt",            # сумма кредита — очевидно изменяемое
    "loan_intent",          # цель кредита — можно переформулировать
    "loan_int_rate",        # ставка — зависит от банка/продукта
    "credit_score",         # кредитный рейтинг — можно улучшить
    "person_emp_exp",       # опыт работы — растёт со временем
    "person_home_ownership",# жильё — можно изменить статус
}

# ── Датасет для страницы администратора ──────
DATASET_DF: pd.DataFrame | None = None
DATASET_LOAD_ERROR: str = ""

def _load_dataset() -> tuple[pd.DataFrame | None, str]:
    """Загружает датасет, пробуя несколько источников."""

    # 1. Ищем CSV рядом с приложением
    local_candidates = [
        "loan_data.csv", "data.csv",
        "loan_approval_classification_data.csv",
        "Dataset.csv", "dataset.csv",
    ]
    for fname in local_candidates:
        p = Path(fname)
        if p.exists():
            print(f"[dataset] Найден локальный файл: {p.resolve()}")
            return pd.read_csv(p), ""

    # 2. kagglehub
    try:
        import kagglehub
        print("[dataset] Скачиваем через kagglehub...")
        ds_path = kagglehub.dataset_download("taweilo/loan-approval-classification-data")
        print(f"[dataset] Путь: {ds_path}")
        print(f"[dataset] Файлы: {os.listdir(ds_path)}")
        for fname in sorted(os.listdir(ds_path)):
            if fname.lower().endswith(".csv"):
                full = os.path.join(ds_path, fname)
                print(f"[dataset] Читаем: {full}")
                df = pd.read_csv(full)
                print(f"[dataset] Загружено {len(df)} строк, колонки: {list(df.columns)}")
                return df, ""
        return None, f"kagglehub скачал датасет в {ds_path}, но CSV не найден: {os.listdir(ds_path)}"
    except Exception as e:
        return None, f"kagglehub ошибка: {e}"

DATASET_DF, DATASET_LOAD_ERROR = _load_dataset()
if DATASET_DF is None:
    print(f"[dataset] ⚠ Датасет не загружен: {DATASET_LOAD_ERROR}")
else:
    print(f"[dataset] ✅ Загружено {len(DATASET_DF)} строк")

# ──────────────────────────────────────────────
# SQLite
# ──────────────────────────────────────────────
DB_PATH = "users.db"

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id       INTEGER PRIMARY KEY AUTOINCREMENT,
            login    TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            is_admin INTEGER NOT NULL DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            token   TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)
    # Add role column if missing (migration)
    try:
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
        conn.commit()
    except Exception:
        pass  # column already exists
    if not conn.execute("SELECT id FROM users WHERE login='admin'").fetchone():
        conn.execute(
            "INSERT INTO users (login, password, is_admin, role) VALUES (?,?,1,'operator')",
            ("admin", hashlib.sha256(b"admin123").hexdigest())
        )
    conn.commit()
    conn.close()

def create_session(user_id: int) -> str:
    token = secrets.token_hex(32)
    conn  = get_db()
    conn.execute("INSERT INTO sessions (token, user_id) VALUES (?,?)", (token, user_id))
    conn.commit()
    conn.close()
    return token

def get_user_by_token(token: str | None) -> dict | None:
    if not token:
        return None
    conn = get_db()
    row  = conn.execute(
        "SELECT u.id, u.login, u.is_admin FROM sessions s "
        "JOIN users u ON s.user_id=u.id WHERE s.token=?", (token,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None

init_db()

# ──────────────────────────────────────────────
# FastAPI
# ──────────────────────────────────────────────
app = FastAPI(title="Loan Approval API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"], allow_credentials=True,
)

if Path("static").exists():
    app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def index():
    return FileResponse("static/index.html") if Path("static/index.html").exists() else {"ok": True}

# ── Auth ─────────────────────────────────────

class AuthReq(BaseModel):
    login: str
    password: str

@app.post("/auth/register")
def register(req: AuthReq):
    conn = get_db()
    if conn.execute("SELECT id FROM users WHERE login=?", (req.login,)).fetchone():
        conn.close(); raise HTTPException(400, "Пользователь уже существует")
    pw = hashlib.sha256(req.password.encode()).hexdigest()
    conn.execute("INSERT INTO users (login,password,is_admin) VALUES (?,?,0)", (req.login, pw))
    conn.commit()
    uid = conn.execute("SELECT id FROM users WHERE login=?", (req.login,)).fetchone()["id"]
    conn.close()
    token = create_session(uid)
    r = JSONResponse({"ok": True, "login": req.login, "is_admin": False, "role": "user"})
    r.set_cookie("session", token, httponly=True, samesite="lax", max_age=86400*7)
    return r

@app.post("/auth/login")
def do_login(req: AuthReq):
    conn = get_db()
    row  = conn.execute("SELECT * FROM users WHERE login=?", (req.login,)).fetchone()
    conn.close()
    pw = hashlib.sha256(req.password.encode()).hexdigest()
    if not row or row["password"] != pw:
        raise HTTPException(401, "Неверный логин или пароль")
    token = create_session(row["id"])
    r = JSONResponse({"ok": True, "login": row["login"], "is_admin": bool(row["is_admin"]), "role": row["role"] or "user"})
    r.set_cookie("session", token, httponly=True, samesite="lax", max_age=86400*7)
    return r

@app.post("/auth/logout")
def logout(session: str | None = Cookie(default=None)):
    if session:
        conn = get_db()
        conn.execute("DELETE FROM sessions WHERE token=?", (session,))
        conn.commit(); conn.close()
    r = JSONResponse({"ok": True})
    r.delete_cookie("session")
    return r

@app.get("/auth/me")
def me(session: str | None = Cookie(default=None)):
    user = get_user_by_token(session)
    if not user:
        return {"logged_in": False}
    conn2 = get_db()
    urow = conn2.execute("SELECT role FROM users WHERE id=?", (user["id"],)).fetchone()
    conn2.close()
    return {"logged_in": True, "login": user["login"], "is_admin": bool(user["is_admin"]), "role": urow["role"] if urow else "user"}

# ── Мета формы ───────────────────────────────

FIELD_LABELS = {
    "person_age":                     "Возраст",
    "person_gender":                  "Пол",
    "person_education":               "Образование",
    "person_income":                  "Годовой доход ($)",
    "person_emp_exp":                 "Опыт работы (лет)",
    "person_home_ownership":          "Жильё",
    "loan_amnt":                      "Сумма кредита ($)",
    "loan_intent":                    "Цель кредита",
    "loan_int_rate":                  "Процентная ставка (%)",
    "cb_person_cred_hist_length":     "Кредитная история (лет)",
    "credit_score":                   "Кредитный рейтинг",
    "previous_loan_defaults_on_file": "Дефолты по кредитам?",
}

CATEGORY_LABELS = {
    "person_gender":     {"male": "Мужской", "female": "Женский"},
    "person_education":  {
        "High School": "Среднее", "Associate": "Неполное высшее",
        "Bachelor": "Бакалавр",  "Master": "Магистр", "Doctorate": "Докторантура",
    },
    "person_home_ownership": {
        "RENT": "Аренда", "OWN": "Собственное", "MORTGAGE": "Ипотека", "OTHER": "Другое",
    },
    "loan_intent": {
        "PERSONAL": "Личные нужды", "EDUCATION": "Образование",
        "MEDICAL":  "Медицина",     "VENTURE":   "Бизнес",
        "HOMEIMPROVEMENT": "Ремонт жилья", "DEBTCONSOLIDATION": "Рефинансирование",
    },
    "previous_loan_defaults_on_file": {"Yes": "Да", "No": "Нет"},
}

@app.get("/meta")
def get_meta():
    fields = []
    for col in FEATURE_COLUMNS:
        if col in HIDDEN_FIELDS:
            continue
        imp   = FEATURE_IMPORTANCE.get(col, 0)
        label = FIELD_LABELS.get(col, col.replace("_"," ").title())
        if col in CAT_COLS:
            cat_lmap = CATEGORY_LABELS.get(col, {})
            options  = [{"value": v, "label": cat_lmap.get(v, v)} for v in LABEL_MAPS[col]]
            fields.append({"name": col, "label": label, "type": "select",
                           "options": options, "importance": imp})
        else:
            s = NUM_STATS.get(col, {})
            fields.append({"name": col, "label": label, "type": "number",
                           "min": s.get("min"), "max": s.get("max"),
                           "mean": s.get("mean"), "median": s.get("median"),
                           "importance": imp})
    fields.sort(key=lambda x: x["importance"], reverse=True)
    return {"fields": fields, "model_accuracy": meta.get("model_accuracy")}

# ── Predict ──────────────────────────────────

class PredictReq(BaseModel):
    data: dict[str, Any]

def encode_row(row_dict: dict) -> pd.DataFrame:
    df = pd.DataFrame([row_dict])
    for col in CAT_COLS:
        le      = encoders[col]
        val_str = str(df[col].iloc[0])
        df[col] = int(le.transform([val_str])[0]) if val_str in le.classes_ else 0
    df[NUM_COLS] = df[NUM_COLS].astype(float)
    return df

@app.post("/predict")
def predict(request: PredictReq):
    data = dict(request.data)

    # ── Вычисляем loan_percent_income автоматически ────────────
    income = float(data.get("person_income") or NUM_STATS.get("person_income",{}).get("median", 1))
    loan   = float(data.get("loan_amnt")     or NUM_STATS.get("loan_amnt",    {}).get("median", 0))
    data["loan_percent_income"] = round(loan / income, 4) if income > 0 else 0.0

    # Заполнить пропуски
    row = {}
    for col in FEATURE_COLUMNS:
        val = data.get(col)
        if val is None:
            val = NUM_STATS[col]["median"] if col in NUM_COLS else list(LABEL_MAPS[col].keys())[0]
        row[col] = val

    df_input      = encode_row(row)
    proba         = model.predict_proba(df_input)[0]
    prob_approved = float(proba[1])
    approved      = prob_approved >= 0.5

    # ── Рекомендации — только ACTIONABLE_FIELDS ────────────────
    TIP_LABELS = {
        "loan_amnt":             "Сумма кредита",
        "loan_intent":           "Цель кредита",
        "loan_int_rate":         "Процентная ставка",
        "credit_score":          "Кредитный рейтинг",
        "person_emp_exp":        "Опыт работы",
        "person_home_ownership": "Статус жилья",
    }

    # Форматирование итогового значения для рекомендации
    def fmt_tip_value(col: str, val) -> str:
        if col == "loan_amnt":        return f"${val:,.0f}"
        if col == "loan_int_rate":    return f"{val:.1f}%"
        if col == "credit_score":     return str(int(round(val)))
        if col == "person_emp_exp":   return f"{int(round(val))} лет"
        return str(round(val, 1))

    # Направление рекомендации, понятное пользователю
    CAT_DIRECTIONS = {
        "loan_intent":           "изменить цель на",
        "person_home_ownership": "изменить статус жилья на",
    }

    tips = []

    for col in ACTIONABLE_FIELDS:
        if col not in FEATURE_COLUMNS:
            continue
        best_imp = 0.0
        best_tip = None

        if col in NUM_COLS:
            s           = NUM_STATS[col]
            current_val = float(data.get(col, s["median"]))

            for delta_factor in [0.10, 0.20, 0.35, 0.50]:
                delta = (s["max"] - s["min"]) * delta_factor
                for new_val in [
                    min(current_val + delta, s["max"]),
                    max(current_val - delta, s["min"]),
                ]:
                    if abs(new_val - current_val) < 1e-6:
                        continue
                    direction = "увеличить до" if new_val > current_val else "уменьшить до"
                    row_mod = row.copy()
                    row_mod[col] = new_val
                    if col == "loan_amnt" and income > 0:
                        row_mod["loan_percent_income"] = new_val / income
                    p   = model.predict_proba(encode_row(row_mod))[0][1]
                    imp = p - prob_approved
                    if imp > best_imp:
                        best_imp = imp
                        best_tip = {
                            "field": col,
                            "label": TIP_LABELS.get(col, col),
                            "direction": direction,
                            "suggested_value": fmt_tip_value(col, new_val),
                            "new_probability": round(p * 100, 1),
                            "improvement":     round(imp * 100, 1),
                        }

        elif col in CAT_COLS:
            current_cat = str(data.get(col, list(LABEL_MAPS[col].keys())[0]))
            cat_lmap    = CATEGORY_LABELS.get(col, {})
            direction   = CAT_DIRECTIONS.get(col, "изменить на")
            for opt in LABEL_MAPS[col]:
                if opt == current_cat:
                    continue
                row_mod      = row.copy()
                row_mod[col] = opt
                p            = model.predict_proba(encode_row(row_mod))[0][1]
                imp          = p - prob_approved
                if imp > best_imp:
                    best_imp = imp
                    best_tip = {
                        "field": col,
                        "label": TIP_LABELS.get(col, col),
                        "direction": direction,
                        "suggested_value": cat_lmap.get(opt, opt),
                        "new_probability": round(p * 100, 1),
                        "improvement":     round(imp * 100, 1),
                    }

        if best_tip and best_imp > 0.02:
            tips.append(best_tip)

    tips.sort(key=lambda x: x["improvement"], reverse=True)
    tips = tips[:5]  # показываем топ-5

    # ── Сильные / слабые стороны ───────────────────────────────
    GOOD_IF_HIGH = {"person_income","credit_score","cb_person_cred_hist_length","person_emp_exp"}
    GOOD_IF_LOW  = {"loan_amnt","loan_int_rate","loan_percent_income"}
    LABELS_RU    = {
        "person_income":              "Доход",
        "credit_score":               "Кредитный рейтинг",
        "loan_amnt":                  "Сумма кредита",
        "loan_int_rate":              "Процентная ставка",
        "loan_percent_income":        "Доля кредита от дохода",
        "cb_person_cred_hist_length": "Кредитная история",
        "person_emp_exp":             "Опыт работы",
    }
    top_pos, top_neg = [], []
    for col, imp in list(FEATURE_IMPORTANCE.items())[:12]:
        if imp < 0.02 or col not in NUM_COLS:
            continue
        val    = float(data.get(col, NUM_STATS[col]["median"]))
        median = NUM_STATS[col]["median"]
        label  = LABELS_RU.get(col, col)
        if (col in GOOD_IF_HIGH and val > median) or (col in GOOD_IF_LOW and val < median):
            top_pos.append(label)
        elif (col in GOOD_IF_HIGH and val <= median) or (col in GOOD_IF_LOW and val >= median):
            top_neg.append(label)

    return {
        "approved":         approved,
        "probability":      round(prob_approved * 100, 1),
        "tips":             tips,
        "positive_factors": top_pos[:3],
        "negative_factors": top_neg[:3],
        "computed": {"loan_percent_income": round(data["loan_percent_income"]*100, 1)},
    }

# ── Admin dataset ─────────────────────────────

@app.get("/admin/dataset/status")
def admin_dataset_status(session: str | None = Cookie(default=None)):
    """Диагностика загрузки датасета."""
    user = get_user_by_token(session)
    if not user or not user["is_admin"]:
        raise HTTPException(403, "Доступ запрещён")
    return {
        "loaded": DATASET_DF is not None,
        "rows":   len(DATASET_DF) if DATASET_DF is not None else 0,
        "error":  DATASET_LOAD_ERROR,
    }

@app.get("/admin/dataset")
def admin_dataset(
    offset: int = 0,
    limit:  int = 30,
    session: str | None = Cookie(default=None),
):
    user = get_user_by_token(session)
    if not user or not user["is_admin"]:
        raise HTTPException(403, "Доступ запрещён")
    if DATASET_DF is None:
        raise HTTPException(503, f"Датасет не загружен. {DATASET_LOAD_ERROR}")

    total   = len(DATASET_DF)
    chunk   = DATASET_DF.iloc[offset: offset + limit]
    columns = list(chunk.columns)

    # Безопасная сериализация: numpy → python, NaN → None
    import math
    def safe(v):
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            return None
        return v

    rows = [[safe(c) for c in r] for r in chunk.values.tolist()]
    return {"total": total, "offset": offset, "limit": limit, "columns": columns, "rows": rows}



# ═══════════════════════════════════════════════════════════════
# МОДУЛЬ 1 — Паспорт жителя
# ═══════════════════════════════════════════════════════════════

@app.get("/citizen/{citizen_id}")
def get_citizen(citizen_id: int, session: str | None = Cookie(default=None)):
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")
    if DATASET_DF is None:
        raise HTTPException(503, "Датасет не загружен")
    if citizen_id < 0 or citizen_id >= len(DATASET_DF):
        raise HTTPException(404, "Житель не найден")

    import math
    row = DATASET_DF.iloc[citizen_id].to_dict()
    safe_row = {}
    for k, v in row.items():
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, float) and math.isnan(v):
            v = None
        safe_row[k] = v

    # Предсказание для этого жителя (если есть все нужные поля)
    prediction = None
    try:
        data = dict(safe_row)
        income = float(data.get("person_income") or 1)
        loan   = float(data.get("loan_amnt")     or 0)
        data["loan_percent_income"] = round(loan / income, 4) if income > 0 else 0.0
        row_enc = {}
        for col in FEATURE_COLUMNS:
            val = data.get(col)
            if val is None:
                val = NUM_STATS[col]["median"] if col in NUM_COLS else list(LABEL_MAPS[col].keys())[0]
            row_enc[col] = val
        df_enc = encode_row(row_enc)
        prob = float(model.predict_proba(df_enc)[0][1])
        prediction = round(prob * 100, 1)
    except Exception:
        pass

    return {"id": citizen_id, "data": safe_row, "approval_probability": prediction}


@app.get("/citizen/{citizen_id}/history")
def get_citizen_history(citizen_id: int, session: str | None = Cookie(default=None)):
    """Симулируем историю — берём соседей по датасету как «прошлые заявки»."""
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")
    if DATASET_DF is None:
        raise HTTPException(503, "Датасет не загружен")

    import math, random
    random.seed(citizen_id)
    # Берём 5 соседних строк как историю заявок
    indices = list(range(max(0, citizen_id - 3), min(len(DATASET_DF), citizen_id + 3)))
    history = []
    for i, idx in enumerate(indices):
        row = DATASET_DF.iloc[idx].to_dict()
        safe_row = {}
        for k, v in row.items():
            if hasattr(v, "item"): v = v.item()
            if isinstance(v, float) and math.isnan(v): v = None
            safe_row[k] = v
        try:
            data = dict(safe_row)
            income = float(data.get("person_income") or 1)
            loan   = float(data.get("loan_amnt") or 0)
            data["loan_percent_income"] = round(loan / income, 4) if income > 0 else 0.0
            row_enc = {}
            for col in FEATURE_COLUMNS:
                val = data.get(col)
                if val is None:
                    val = NUM_STATS[col]["median"] if col in NUM_COLS else list(LABEL_MAPS[col].keys())[0]
                row_enc[col] = val
            df_enc = encode_row(row_enc)
            prob = float(model.predict_proba(df_enc)[0][1])
            history.append({
                "application_id": f"APP-{2020 + i}-{idx:04d}",
                "year": 2020 + i,
                "loan_amnt": safe_row.get("loan_amnt"),
                "loan_intent": safe_row.get("loan_intent"),
                "probability": round(prob * 100, 1),
                "approved": prob >= 0.5,
            })
        except Exception:
            pass
    return {"citizen_id": citizen_id, "history": history}


# ═══════════════════════════════════════════════════════════════
# МОДУЛЬ 2 — Демографическая аналитика (районы Беларуси)
# ═══════════════════════════════════════════════════════════════

# Средняя зарплата по Беларуси ~700 USD/мес → ~8 400 USD/год (2024, Белстат).
# Датасет содержит американские доходы (медиана ~65k USD).
# Масштабируем: 8400 / 65000 ≈ 0.129
BY_INCOME_SCALE = 8_400 / 65_000
BY_LOAN_SCALE   = 4_000 / 30_000   # средний потребкредит РБ ~4 000 USD

# Районы Беларуси: вес ≈ доля населения, income_k — коэффициент к средней зарплате
BY_DISTRICTS: list[dict] = [
    {"name": "г. Минск",            "oblast": "г. Минск",           "weight": 0.200, "income_k": 1.35},
    {"name": "Минский район",       "oblast": "Минская область",    "weight": 0.050, "income_k": 1.10},
    {"name": "Борисовский р-н",     "oblast": "Минская область",    "weight": 0.030, "income_k": 0.95},
    {"name": "Молодечненский р-н",  "oblast": "Минская область",    "weight": 0.025, "income_k": 0.92},
    {"name": "Солигорский р-н",     "oblast": "Минская область",    "weight": 0.025, "income_k": 1.05},
    {"name": "г. Брест",            "oblast": "Брестская область",  "weight": 0.060, "income_k": 1.00},
    {"name": "Барановичский р-н",   "oblast": "Брестская область",  "weight": 0.030, "income_k": 0.90},
    {"name": "Пинский р-н",         "oblast": "Брестская область",  "weight": 0.025, "income_k": 0.88},
    {"name": "Брестский р-н",       "oblast": "Брестская область",  "weight": 0.020, "income_k": 0.87},
    {"name": "г. Витебск",          "oblast": "Витебская область",  "weight": 0.050, "income_k": 0.96},
    {"name": "Оршанский р-н",       "oblast": "Витебская область",  "weight": 0.020, "income_k": 0.88},
    {"name": "Полоцкий р-н",        "oblast": "Витебская область",  "weight": 0.018, "income_k": 0.90},
    {"name": "Витебский р-н",       "oblast": "Витебская область",  "weight": 0.015, "income_k": 0.84},
    {"name": "Глубокский р-н",      "oblast": "Витебская область",  "weight": 0.010, "income_k": 0.82},
    {"name": "Лепельский р-н",      "oblast": "Витебская область",  "weight": 0.008, "income_k": 0.81},
    {"name": "г. Гомель",           "oblast": "Гомельская область", "weight": 0.060, "income_k": 0.97},
    {"name": "Жлобинский р-н",      "oblast": "Гомельская область", "weight": 0.022, "income_k": 1.02},
    {"name": "Мозырский р-н",       "oblast": "Гомельская область", "weight": 0.020, "income_k": 0.93},
    {"name": "Гомельский р-н",      "oblast": "Гомельская область", "weight": 0.018, "income_k": 0.86},
    {"name": "Речицкий р-н",        "oblast": "Гомельская область", "weight": 0.012, "income_k": 0.88},
    {"name": "Светлогорский р-н",   "oblast": "Гомельская область", "weight": 0.010, "income_k": 0.90},
    {"name": "г. Гродно",           "oblast": "Гродненская область","weight": 0.050, "income_k": 0.98},
    {"name": "Лидский р-н",         "oblast": "Гродненская область","weight": 0.022, "income_k": 0.90},
    {"name": "Гродненский р-н",     "oblast": "Гродненская область","weight": 0.018, "income_k": 0.87},
    {"name": "Слонимский р-н",      "oblast": "Гродненская область","weight": 0.012, "income_k": 0.84},
    {"name": "г. Могилёв",          "oblast": "Могилёвская область","weight": 0.050, "income_k": 0.95},
    {"name": "Бобруйский р-н",      "oblast": "Могилёвская область","weight": 0.022, "income_k": 0.91},
    {"name": "Могилёвский р-н",     "oblast": "Могилёвская область","weight": 0.018, "income_k": 0.86},
    {"name": "Осиповичский р-н",    "oblast": "Могилёвская область","weight": 0.010, "income_k": 0.84},
    {"name": "Белыничский р-н",     "oblast": "Могилёвская область","weight": 0.007, "income_k": 0.80},
]

_DN  = [d["name"]    for d in BY_DISTRICTS]
_DW  = [d["weight"]  for d in BY_DISTRICTS]
_DIK = {d["name"]: d["income_k"] for d in BY_DISTRICTS}
_DOB = {d["name"]: d["oblast"]   for d in BY_DISTRICTS}
_ws  = sum(_DW)
_DW  = [w / _ws for w in _DW]
BY_REGIONS = sorted({d["oblast"] for d in BY_DISTRICTS})

import numpy as _np

def _assign_regions(df: pd.DataFrame) -> pd.DataFrame:
    if df is None:
        return None
    rng = _np.random.default_rng(42)
    df  = df.copy()
    df["district"] = rng.choice(_DN, size=len(df), p=_DW)
    df["region"]   = df["district"].map(_DOB)
    if "person_income" in df.columns:
        ik = df["district"].map(_DIK).fillna(1.0)
        df["person_income_by"] = (df["person_income"] * BY_INCOME_SCALE * ik).round(0)
    if "loan_amnt" in df.columns:
        df["loan_amnt_by"] = (df["loan_amnt"] * BY_LOAN_SCALE).round(0)
    return df

DATASET_WITH_REGIONS: pd.DataFrame | None = None
if DATASET_DF is not None:
    DATASET_WITH_REGIONS = _assign_regions(DATASET_DF)
    print(f"[regions] {DATASET_WITH_REGIONS['district'].nunique()} районов назначено")



@app.get("/analytics/overview")
def analytics_overview(session: str | None = Cookie(default=None)):
    """Общая статистика по всему датасету."""
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")
    if DATASET_DF is None:
        raise HTTPException(503, "Датасет не загружен")

    df = DATASET_DF
    target_col = meta.get("target_col", df.columns[-1])

    total = len(df)
    approved_count = int((df[target_col] == 1).sum()) if target_col in df.columns else 0
    approval_rate  = round(approved_count / total * 100, 1) if total else 0

    # Распределение по образованию
    edu_col = "person_education" if "person_education" in df.columns else None
    edu_dist = {}
    if edu_col:
        edu_labels = {
            "High School": "Среднее", "Associate": "Неполное высшее",
            "Bachelor": "Бакалавр", "Master": "Магистр", "Doctorate": "Докторантура",
        }
        counts = df[edu_col].value_counts().to_dict()
        edu_dist = {edu_labels.get(k, k): int(v) for k, v in counts.items()}

    # Распределение по жилью
    home_col = "person_home_ownership" if "person_home_ownership" in df.columns else None
    home_dist = {}
    if home_col:
        home_labels = {"RENT": "Аренда", "OWN": "Собственное", "MORTGAGE": "Ипотека", "OTHER": "Другое"}
        counts = df[home_col].value_counts().to_dict()
        home_dist = {home_labels.get(k, k): int(v) for k, v in counts.items()}

    # Гистограмма возрастов (бины по 10 лет)
    age_hist = {}
    if "person_age" in df.columns:
        bins = [18, 28, 38, 48, 58, 68, 100]
        labels = ["18–27", "28–37", "38–47", "48–57", "58–67", "68+"]
        df2 = df.copy()
        df2["age_bin"] = pd.cut(df["person_age"], bins=bins, labels=labels, right=False)
        age_hist = df2["age_bin"].value_counts().sort_index().to_dict()
        age_hist = {str(k): int(v) for k, v in age_hist.items()}

    # Цели кредита
    intent_col = "loan_intent" if "loan_intent" in df.columns else None
    intent_dist = {}
    if intent_col:
        intent_labels = {
            "PERSONAL": "Личные нужды", "EDUCATION": "Образование",
            "MEDICAL": "Медицина",       "VENTURE":   "Бизнес",
            "HOMEIMPROVEMENT": "Ремонт", "DEBTCONSOLIDATION": "Рефинансирование",
        }
        counts = df[intent_col].value_counts().to_dict()
        intent_dist = {intent_labels.get(k, k): int(v) for k, v in counts.items()}

    # Средние по числовым
    numeric_means = {}
    for col in ["person_income", "loan_amnt", "loan_int_rate", "credit_score", "person_emp_exp"]:
        if col in df.columns:
            numeric_means[col] = round(float(df[col].mean()), 2)

    return {
        "total": total,
        "approved_count": approved_count,
        "approval_rate": approval_rate,
        "education_distribution": edu_dist,
        "home_ownership_distribution": home_dist,
        "age_histogram": age_hist,
        "loan_intent_distribution": intent_dist,
        "numeric_means": numeric_means,
    }


@app.get("/analytics/regions")
def analytics_regions(
    level: str = "district",  # "district" | "oblast"
    session: str | None = Cookie(default=None),
):
    """Статистика по районам / областям Беларуси с белорусскими деньгами."""
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")
    if DATASET_WITH_REGIONS is None:
        raise HTTPException(503, "Датасет не загружен")

    df = DATASET_WITH_REGIONS
    target_col = meta.get("target_col", "loan_status")
    group_col  = "district" if level == "district" else "region"
    groups     = _DN if level == "district" else BY_REGIONS

    result = []
    for grp in groups:
        sub = df[df[group_col] == grp]
        if len(sub) == 0:
            continue
        total    = len(sub)
        approved = int((sub[target_col] == 1).sum()) if target_col in sub.columns else 0
        # Белорусские деньги (USD)
        inc_col  = "person_income_by" if "person_income_by" in sub.columns else "person_income"
        loan_col = "loan_amnt_by"     if "loan_amnt_by"     in sub.columns else "loan_amnt"
        oblast   = _DOB.get(grp, grp) if level == "district" else grp
        result.append({
            "region":           grp,
            "oblast":           oblast,
            "total":            total,
            "approved":         approved,
            "approval_rate":    round(approved / total * 100, 1) if total else 0,
            "avg_income":       round(float(sub[inc_col].mean()),  0) if inc_col in sub.columns else None,
            "avg_credit_score": round(float(sub["credit_score"].mean()), 0) if "credit_score" in sub.columns else None,
            "avg_loan_amnt":    round(float(sub[loan_col].mean()), 0) if loan_col in sub.columns else None,
        })
    return {"regions": result, "level": level}


@app.get("/analytics/income-buckets")
def analytics_income_buckets(session: str | None = Cookie(default=None)):
    """Одобряемость по доходным группам."""
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")
    if DATASET_DF is None:
        raise HTTPException(503, "Датасет не загружен")

    df = DATASET_DF.copy()
    target_col = meta.get("target_col", df.columns[-1])
    if "person_income" not in df.columns:
        raise HTTPException(400, "Нет колонки person_income")

    # Используем масштабированный доход (белорусский USD-эквивалент)
    inc_col = "person_income_by" if "person_income_by" in df.columns else "person_income"
    # Диапазоны: до ~$3k/год (бедность), $3–6k (низкий), $6–10k (средний),
    #            $10–15k (выше среднего), > $15k (высокий) — по меркам РБ
    bins   = [0, 3000, 6000, 10000, 15000, float("inf")]
    labels = ["до $3k", "$3k–6k", "$6k–10k", "$10k–15k", "свыше $15k"]
    df["income_bucket"] = pd.cut(df[inc_col], bins=bins, labels=labels, right=False)

    result = []
    for label in labels:
        sub = df[df["income_bucket"] == label]
        total = len(sub)
        approved = int((sub[target_col] == 1).sum()) if target_col in sub.columns else 0
        result.append({
            "bucket": label,
            "total": total,
            "approved": approved,
            "approval_rate": round(approved / total * 100, 1) if total else 0,
        })
    return {"buckets": result}


# ═══════════════════════════════════════════════════════════════
# МОДУЛЬ 4 — Роли и журнал аудита
# ═══════════════════════════════════════════════════════════════

def init_db_extended():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id    INTEGER,
            login      TEXT,
            action     TEXT NOT NULL,
            detail     TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        )
    """)
    # Добавить роль если нет
    try:
        conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'operator'")
    except Exception:
        pass
    conn.commit()
    conn.close()

init_db_extended()

def log_action(user: dict | None, action: str, detail: str = ""):
    conn = get_db()
    conn.execute(
        "INSERT INTO audit_log (user_id, login, action, detail) VALUES (?,?,?,?)",
        (user["id"] if user else None, user["login"] if user else "anonymous", action, detail)
    )
    conn.commit()
    conn.close()


@app.get("/admin/users")
def list_users(session: str | None = Cookie(default=None)):
    user = get_user_by_token(session)
    if not user or not user["is_admin"]:
        raise HTTPException(403, "Доступ запрещён")
    conn = get_db()
    rows = conn.execute("SELECT id, login, is_admin, role FROM users").fetchall()
    conn.close()
    return {"users": [dict(r) for r in rows]}


class UpdateRoleReq(BaseModel):
    user_id: int
    role: str  # operator | user

@app.post("/admin/users/role")
def update_role(req: UpdateRoleReq, session: str | None = Cookie(default=None)):
    user = get_user_by_token(session)
    if not user or not user["is_admin"]:
        raise HTTPException(403, "Доступ запрещён")
    if req.role not in ("operator", "user"):
        raise HTTPException(400, "Допустимые роли: operator, user")
    # Защита: нельзя изменить роль самому себе или другому администратору
    conn = get_db()
    target = conn.execute("SELECT is_admin FROM users WHERE id=?", (req.user_id,)).fetchone()
    if not target:
        conn.close()
        raise HTTPException(404, "Пользователь не найден")
    if target["is_admin"]:
        conn.close()
        raise HTTPException(400, "Нельзя изменить роль администратора")
    conn.execute("UPDATE users SET role=? WHERE id=?", (req.role, req.user_id))
    conn.commit()
    conn.close()
    log_action(user, "update_role", f"user_id={req.user_id} role={req.role}")
    return {"ok": True}


@app.get("/admin/audit")
def get_audit(
    offset: int = 0, limit: int = 50,
    session: str | None = Cookie(default=None)
):
    user = get_user_by_token(session)
    if not user or not user["is_admin"]:
        raise HTTPException(403, "Доступ запрещён")
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM audit_log ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)
    ).fetchall()
    total = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    conn.close()
    return {"total": total, "logs": [dict(r) for r in rows]}


# ═══════════════════════════════════════════════════════════════
# МОДУЛЬ 5 — Пакетная оценка заявок
# ═══════════════════════════════════════════════════════════════

from fastapi import UploadFile, File
import io, csv, math as _math

@app.post("/batch/predict")
async def batch_predict(
    file: UploadFile = File(...),
    session: str | None = Cookie(default=None),
):
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")

    content = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(content))
    except Exception as e:
        raise HTTPException(400, f"Не удалось прочитать CSV: {e}")

    results = []
    for _, r in df_in.iterrows():
        data = dict(r)
        income = float(data.get("person_income") or 1)
        loan   = float(data.get("loan_amnt")     or 0)
        data["loan_percent_income"] = round(loan / income, 4) if income > 0 else 0.0
        row_enc = {}
        for col in FEATURE_COLUMNS:
            val = data.get(col)
            if val is None or (isinstance(val, float) and _math.isnan(val)):
                val = NUM_STATS[col]["median"] if col in NUM_COLS else list(LABEL_MAPS[col].keys())[0]
            row_enc[col] = val
        try:
            df_enc = encode_row(row_enc)
            prob   = float(model.predict_proba(df_enc)[0][1])
        except Exception:
            prob = 0.0
        results.append({**data, "approval_probability": round(prob * 100, 1), "approved": prob >= 0.5})

    log_action(user, "batch_predict", f"rows={len(results)}")

    # Вернуть CSV
    from fastapi.responses import StreamingResponse
    out_df = pd.DataFrame(results)
    buf = io.StringIO()
    out_df.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=batch_results.csv"},
    )


# ═══════════════════════════════════════════════════════════════
# МОДУЛЬ 6 — Сценарное планирование
# ═══════════════════════════════════════════════════════════════

class ScenarioReq(BaseModel):
    base_data: dict[str, Any]
    sweep_field: str          # поле для перебора
    sweep_values: list[float | str]  # значения для перебора

@app.post("/scenario/sweep")
def scenario_sweep(req: ScenarioReq, session: str | None = Cookie(default=None)):
    user = get_user_by_token(session)
    if not user:
        raise HTTPException(401, "Требуется авторизация")

    base = dict(req.base_data)
    income = float(base.get("person_income") or 1)
    base["loan_percent_income"] = round(float(base.get("loan_amnt", 0)) / income, 4) if income > 0 else 0.0

    results = []
    for val in req.sweep_values:
        data = base.copy()
        data[req.sweep_field] = val
        if req.sweep_field == "loan_amnt" and income > 0:
            data["loan_percent_income"] = float(val) / income
        row_enc = {}
        for col in FEATURE_COLUMNS:
            v = data.get(col)
            if v is None:
                v = NUM_STATS[col]["median"] if col in NUM_COLS else list(LABEL_MAPS[col].keys())[0]
            row_enc[col] = v
        try:
            df_enc = encode_row(row_enc)
            prob   = float(model.predict_proba(df_enc)[0][1])
        except Exception:
            prob = 0.0
        results.append({"value": val, "probability": round(prob * 100, 1)})

    return {
        "sweep_field": req.sweep_field,
        "results": results,
        "field_label": FIELD_LABELS.get(req.sweep_field, req.sweep_field),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
